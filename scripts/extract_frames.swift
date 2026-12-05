import AVFoundation
import CoreImage
import Foundation
import ImageIO

func failure(_ message: String) -> NSError {
    NSError(domain: "Frame extraction", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
}

func nanoseconds(_ time: CMTime) -> Int64 {
    CMTimeConvertScale(time, timescale: 1_000_000_000, method: .roundHalfAwayFromZero).value
}

func openReader(_ asset: AVAsset, _ track: AVAssetTrack, settings: [String: Any]? = nil) throws
    -> (AVAssetReader, AVAssetReaderTrackOutput)
{
    let reader = try AVAssetReader(asset: asset)
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: settings)
    guard reader.canAdd(output) else { throw failure("Cannot read the \(track.mediaType.rawValue) track") }
    reader.add(output)
    return (reader, output)
}

func captureTimes(_ asset: AVAsset) async throws -> [(pts: Int64, epoch: Int64)] {
    var times: [(pts: Int64, epoch: Int64)] = []
    for track in try await asset.loadTracks(withMediaType: .metadata) {
        let (reader, output) = try openReader(asset, track)
        let adaptor = AVAssetReaderOutputMetadataAdaptor(assetReaderTrackOutput: output)
        guard reader.startReading() else { throw reader.error ?? failure("Cannot read metadata") }
        while let group = adaptor.nextTimedMetadataGroup() {
            for item in group.items where item.identifier?.rawValue == "mdta/sensor_logger.epoch_timestamp" {
                guard let epoch = try await item.load(.value) as? NSNumber,
                      epoch.int64Value > 0, group.timeRange.start.isNumeric else {
                    throw failure("Invalid SensorLogger capture timestamp")
                }
                times.append((nanoseconds(group.timeRange.start), epoch.int64Value))
            }
        }
        guard reader.status == .completed else { throw reader.error ?? failure("Incomplete metadata track") }
    }
    return times.sorted { $0.pts < $1.pts }
}

func extract(_ video: URL, to outputFolder: URL, fps: Double?) async throws {
    let asset = AVURLAsset(url: video)
    guard let track = try await asset.loadTracks(withMediaType: .video).first else {
        throw failure("No video track in \(video.lastPathComponent)")
    }
    let captures = try await captureTimes(asset)
    guard let filenameMS = Int64(video.deletingPathExtension().lastPathComponent),
          (1_000_000_000_000...9_999_999_999_999).contains(filenameMS),
          filenameMS <= Int64.max / 1_000_000 else {
        throw failure("Expected an epoch-millisecond MP4 filename")
    }

    let trackTransform = try await track.load(.preferredTransform)
    // The track transform uses a top-left origin. Core Image uses a bottom-left origin.
    let transform = CGAffineTransform(
        a: trackTransform.a, b: -trackTransform.b, c: -trackTransform.c,
        d: trackTransform.d, tx: 0, ty: 0
    )
    let context = CIContext()
    guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) else {
        throw failure("Cannot initialise the output color space")
    }

    let (reader, output) = try openReader(
        asset, track, settings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
    )
    guard reader.startReading() else { throw reader.error ?? failure("Cannot decode video") }
    print("image,video_pts_ns,timestamp_ns,timestamp_source")
    var firstPTS: CMTime?
    var lastPTS: CMTime?
    var slot = 0.0
    var captureIndex = 0
    var nextFrameIndex = 0
    while let sample = output.copyNextSampleBuffer() {
        guard CMSampleBufferGetNumSamples(sample) > 0 else { continue }
        let pts = CMSampleBufferGetPresentationTimeStamp(sample)
        guard pts.isNumeric, lastPTS.map({ pts > $0 }) ?? true else {
            throw failure("Expected increasing video presentation timestamps")
        }
        lastPTS = pts
        if firstPTS == nil { firstPTS = pts }
        let frameIndex = nextFrameIndex
        nextFrameIndex += 1
        let relativePTS = pts - (firstPTS ?? pts)
        if let fps {
            guard relativePTS.seconds >= slot / fps else { continue }
            slot = max(slot + 1, floor(relativePTS.seconds * fps) + 1)
        }

        let (fallbackEpoch, overflow) = (filenameMS * 1_000_000)
            .addingReportingOverflow(nanoseconds(relativePTS))
        guard !overflow else { throw failure("Video timestamp exceeds the supported epoch range") }
        let absolutePTS = nanoseconds(pts)
        let epoch: Int64
        let source: String
        if captures.isEmpty {
            epoch = fallbackEpoch
            source = "filename_pts"
        } else if frameIndex == 0, let first = captures.first,
                  abs(first.epoch - filenameMS * 1_000_000) <= 1_000_000 {
            // Sensor Logger names the video after the first capture, even if the metadata
            // track starts later in the MP4 presentation timeline.
            epoch = first.epoch
            source = "embedded"
        } else {
            while captureIndex + 1 < captures.count,
                  abs(captures[captureIndex + 1].pts - absolutePTS)
                      < abs(captures[captureIndex].pts - absolutePTS) {
                captureIndex += 1
            }
            let capture = captures[captureIndex]
            if abs(capture.pts - absolutePTS) <= 20_000_000 {
                epoch = capture.epoch
                source = "embedded"
            } else if fps == nil {
                epoch = fallbackEpoch
                source = "filename_pts_unmatched"
            } else {
                throw failure("No capture timestamp within 20 ms of video frame \(frameIndex)")
            }
        }

        let name = "frame_\(frameIndex).jpg"
        guard let pixels = CMSampleBufferGetImageBuffer(sample) else {
            throw failure("Missing image buffer for video frame \(frameIndex)")
        }
        let rotated = CIImage(cvPixelBuffer: pixels).transformed(by: transform)
        let image = rotated.transformed(
            by: CGAffineTransform(translationX: -rotated.extent.minX, y: -rotated.extent.minY)
        )
        try context.writeJPEGRepresentation(
            of: image, to: outputFolder.appendingPathComponent(name), colorSpace: colorSpace,
            options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.92]
        )
        print("\(name),\(nanoseconds(relativePTS)),\(epoch),\(source)")
    }
    guard reader.status == .completed else { throw reader.error ?? failure("Incomplete video track") }
    guard firstPTS != nil else { throw failure("Empty video track") }
}

do {
    let args = CommandLine.arguments
    guard args.count == 4 else {
        throw failure("Usage: swift extract_frames.swift VIDEO OUTPUT_DIRECTORY FPS|all")
    }
    let fps = Double(args[3])
    if args[3] != "all" && !(fps.map { $0.isFinite && $0 > 0 } ?? false) {
        throw failure("Frame rate must be a finite positive number or all")
    }
    try await extract(URL(fileURLWithPath: args[1]), to: URL(fileURLWithPath: args[2]), fps: fps)
} catch {
    FileHandle.standardError.write(Data("\(error.localizedDescription)\n".utf8))
    exit(1)
}
