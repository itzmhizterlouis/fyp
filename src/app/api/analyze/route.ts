import { spawn } from "node:child_process";
import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";
import { randomUUID } from "node:crypto";
import ffmpegPath from "ffmpeg-static";
import { getYoloV10Detector, type Detection, type Detector } from "../../../lib/yolov10-detector";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const COARSE_SCAN_FPS = 10;
const REFINEMENT_FPS = 15;
const FRAME_WIDTH = 640;
const DETECTION_MODEL_LABEL = "YOLOv10n";
const PERSON_SCORE_THRESHOLD = 0.35;
const MIN_EVENT_SECONDS = 0.15;
const MIN_EVENT_FRAMES = 2;
const MIN_ACTIVATION_FRAMES = 2;
const MAX_UPLOAD_BYTES = 300 * 1024 * 1024;
const FRAME_BRIGHTNESS = 0.04;
const FRAME_CONTRAST = 1.18;
const FRAME_SATURATION = 1.06;
const COARSE_GAP_SECONDS = 2 / COARSE_SCAN_FPS + 0.02;
const REFINEMENT_GAP_SECONDS = 2 / REFINEMENT_FPS + 0.02;
const WINDOW_MERGE_GAP_SECONDS = 4.25;
const REFINEMENT_PADDING_SECONDS = 1;

type FlaggedEvent = {
  startSeconds: number;
  endSeconds: number;
  startTimestamp: string;
  endTimestamp: string;
  confidence: number;
  reason: string;
};

type AnalysisResponse = {
  sourceFile: string;
  sampleFps: number;
  refinementFps: number;
  analyzedFrames: number;
  estimatedDurationSeconds: number;
  personFrameRatio: number;
  detectionModel: string;
  flaggedEvents: FlaggedEvent[];
  note: string;
};

type ExtractedFrame = {
  path: string;
  timestampSeconds: number;
};

type RunningWindow = {
  startSeconds: number;
  lastPersonSeconds: number;
  peakConfidence: number;
  personFrameCount: number;
};

type PendingWindow = {
  startSeconds: number;
  lastPositiveIndex: number;
  peakConfidence: number;
  personFrameCount: number;
  positiveFrameCount: number;
};

type WindowOptions = {
  minEventSeconds: number;
  minEventFrames: number;
  minActivationFrames: number;
  maxGapSeconds: number;
  reason: string;
};

function isUploadFile(value: FormDataEntryValue | null): value is File {
  return (
    typeof value === "object" &&
    value !== null &&
    "name" in value &&
    "size" in value &&
    "arrayBuffer" in value &&
    typeof (value as { arrayBuffer?: unknown }).arrayBuffer === "function"
  );
}

async function getDetector() {
  return getYoloV10Detector();
}

function isPersonLabel(label: string): boolean {
  return label.toLowerCase() === "person";
}

function getBestPersonDetection(detections: Detection[]): Detection | null {
  const personDetections = detections.filter((detection) => isPersonLabel(detection.label));
  return personDetections.reduce<Detection | null>((best, detection) => {
    if (!best || detection.score > best.score) {
      return detection;
    }
    return best;
  }, null);
}

function secondsToTimestamp(totalSeconds: number): string {
  const hundredthsTotal = Math.max(0, Math.round(totalSeconds * 100));
  const wholeSeconds = Math.floor(hundredthsTotal / 100);
  const hundredths = hundredthsTotal % 100;
  const h = Math.floor(wholeSeconds / 3600);
  const m = Math.floor((wholeSeconds % 3600) / 60);
  const s = wholeSeconds % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(
    s
  ).padStart(2, "0")}.${String(hundredths).padStart(2, "0")}`;
}

function normalizeSeconds(totalSeconds: number): number {
  return Number(Math.max(0, totalSeconds).toFixed(3));
}

function parseShowInfoTimestamps(stderr: string): number[] {
  const matches = [...stderr.matchAll(/pts_time:(-?\d+(?:\.\d+)?)/g)];
  return matches.map((match) => Number(match[1])).filter((value) => Number.isFinite(value));
}

async function runCommand(args: string[]) {
  const binaryPath = ffmpegPath;
  if (!binaryPath) {
    throw new Error("FFmpeg binary unavailable. Try reinstalling dependencies.");
  }

  return new Promise<string>((resolve, reject) => {
    const proc = spawn(binaryPath, args, { stdio: ["ignore", "ignore", "pipe"] });
    let stderr = "";

    proc.stderr.on("data", (chunk) => {
      stderr += chunk.toString();
    });

    proc.on("error", reject);
    proc.on("close", (code) => {
      if (code === 0) {
        resolve(stderr);
        return;
      }
      reject(new Error(stderr || `FFmpeg exited with code ${code}`));
    });
  });
}

function closeWindow(window: RunningWindow, options: WindowOptions): FlaggedEvent | null {
  const spanSeconds = window.lastPersonSeconds - window.startSeconds;
  if (spanSeconds < options.minEventSeconds || window.personFrameCount < options.minEventFrames) {
    return null;
  }

  const startSeconds = normalizeSeconds(window.startSeconds);
  const endSeconds = normalizeSeconds(window.lastPersonSeconds);
  return {
    startSeconds,
    endSeconds,
    startTimestamp: secondsToTimestamp(startSeconds),
    endTimestamp: secondsToTimestamp(endSeconds),
    confidence: Number(window.peakConfidence.toFixed(2)),
    reason: options.reason,
  };
}

async function extractFrames(options: {
  sourceVideoPath: string;
  outputDir: string;
  fps: number;
  seekStartSeconds?: number;
  durationSeconds?: number;
}): Promise<ExtractedFrame[]> {
  const {
    sourceVideoPath,
    outputDir,
    fps,
    seekStartSeconds = 0,
    durationSeconds,
  } = options;

  await fs.mkdir(outputDir, { recursive: true });

  const args = [
    "-hide_banner",
    "-nostats",
    "-loglevel",
    "info",
    "-y",
    "-i",
    sourceVideoPath,
    "-an",
    "-sn",
  ];

  if (seekStartSeconds > 0) {
    args.push("-ss", String(seekStartSeconds));
  }

  if (durationSeconds !== undefined) {
    args.push("-t", String(durationSeconds));
  }

  args.push(
    "-vf",
    [
      `fps=${fps}`,
      `scale=${FRAME_WIDTH}:-2:flags=bicubic`,
      `eq=brightness=${FRAME_BRIGHTNESS}:contrast=${FRAME_CONTRAST}:saturation=${FRAME_SATURATION}`,
      "showinfo",
    ].join(","),
    "-q:v",
    "8",
    path.join(outputDir, "frame-%06d.jpg")
  );

  const stderr = await runCommand(args);
  const timestamps = parseShowInfoTimestamps(stderr);
  const files = (await fs.readdir(outputDir))
    .filter((name) => name.endsWith(".jpg"))
    .sort((left, right) => left.localeCompare(right));

  return files.map((file, index) => {
    const fallbackTimestamp = seekStartSeconds + index / fps;
    const timestampSeconds = timestamps[index] ?? fallbackTimestamp;
    return {
      path: path.join(outputDir, file),
      timestampSeconds: normalizeSeconds(timestampSeconds),
    };
  });
}

async function collectFlaggedWindows(
  frames: ExtractedFrame[],
  detector: Detector,
  threshold: number,
  options: WindowOptions
): Promise<{ windows: FlaggedEvent[]; personFrameCount: number }> {
  const windows: FlaggedEvent[] = [];
  let runningWindow: RunningWindow | null = null;
  let pendingWindow: PendingWindow | null = null;
  let personFrameCount = 0;

  for (const [index, frame] of frames.entries()) {
    const detections = await detector(frame.path, {
      threshold,
    });
    const bestPersonDetection = getBestPersonDetection(detections);

    if (bestPersonDetection) {
      personFrameCount += 1;

      if (!runningWindow) {
        if (!pendingWindow || index !== pendingWindow.lastPositiveIndex + 1) {
          pendingWindow = {
            startSeconds: frame.timestampSeconds,
            lastPositiveIndex: index,
            peakConfidence: bestPersonDetection.score,
            personFrameCount: 1,
            positiveFrameCount: 1,
          };
        } else {
          pendingWindow.lastPositiveIndex = index;
          pendingWindow.personFrameCount += 1;
          pendingWindow.positiveFrameCount += 1;
          pendingWindow.peakConfidence = Math.max(
            pendingWindow.peakConfidence,
            bestPersonDetection.score
          );
        }

        if (pendingWindow.positiveFrameCount < options.minActivationFrames) {
          continue;
        }

        runningWindow = {
          startSeconds: pendingWindow.startSeconds,
          lastPersonSeconds: frame.timestampSeconds,
          peakConfidence: pendingWindow.peakConfidence,
          personFrameCount: pendingWindow.personFrameCount,
        };
        pendingWindow = null;
        continue;
      }

      pendingWindow = null;

      const gapSeconds = frame.timestampSeconds - runningWindow.lastPersonSeconds;
      if (gapSeconds <= options.maxGapSeconds) {
        runningWindow.lastPersonSeconds = frame.timestampSeconds;
        runningWindow.personFrameCount += 1;
        runningWindow.peakConfidence = Math.max(
          runningWindow.peakConfidence,
          bestPersonDetection.score
        );
        continue;
      }

      const maybeWindow = closeWindow(runningWindow, options);
      if (maybeWindow) {
        windows.push(maybeWindow);
      }

      runningWindow = {
        startSeconds: frame.timestampSeconds,
        lastPersonSeconds: frame.timestampSeconds,
        peakConfidence: bestPersonDetection.score,
        personFrameCount: 1,
      };
      continue;
    }

    pendingWindow = null;

    if (!runningWindow) {
      continue;
    }

    const gapSeconds = frame.timestampSeconds - runningWindow.lastPersonSeconds;
    if (gapSeconds > options.maxGapSeconds) {
      const maybeWindow = closeWindow(runningWindow, options);
      if (maybeWindow) {
        windows.push(maybeWindow);
      }
      runningWindow = null;
    }
  }

  if (runningWindow) {
    const maybeWindow = closeWindow(runningWindow, options);
    if (maybeWindow) {
      windows.push(maybeWindow);
    }
  }

  return { windows, personFrameCount };
}

function mergeFlaggedWindows(windows: FlaggedEvent[], maxGapSeconds: number): FlaggedEvent[] {
  const sortedWindows = [...windows].sort((left, right) => {
    if (left.startSeconds !== right.startSeconds) {
      return left.startSeconds - right.startSeconds;
    }
    return left.endSeconds - right.endSeconds;
  });

  const mergedWindows: FlaggedEvent[] = [];

  for (const window of sortedWindows) {
    const lastWindow = mergedWindows[mergedWindows.length - 1];
    if (!lastWindow || window.startSeconds - lastWindow.endSeconds > maxGapSeconds) {
      mergedWindows.push({ ...window });
      continue;
    }

    lastWindow.startSeconds = Math.min(lastWindow.startSeconds, window.startSeconds);
    lastWindow.endSeconds = Math.max(lastWindow.endSeconds, window.endSeconds);
    lastWindow.startTimestamp = secondsToTimestamp(lastWindow.startSeconds);
    lastWindow.endTimestamp = secondsToTimestamp(lastWindow.endSeconds);
    lastWindow.confidence = Number(
      Math.max(lastWindow.confidence, window.confidence).toFixed(2)
    );
  }

  return mergedWindows;
}

export async function POST(request: Request) {
  const workspace = path.join(os.tmpdir(), `intruder-flagger-${randomUUID()}`);
  const sourceVideoPath = path.join(workspace, "input-video");
  const coarseFramesDir = path.join(workspace, "coarse-frames");
  const refineRootDir = path.join(workspace, "refine-frames");

  try {
    const formData = await request.formData();
    const video = formData.get("video");
    if (!isUploadFile(video)) {
      return Response.json({ error: "No video file received." }, { status: 400 });
    }

    if (video.size > MAX_UPLOAD_BYTES) {
      return Response.json(
        {
          error:
            "Video is too large for this demo. Keep uploads at or below 300MB.",
        },
        { status: 400 }
      );
    }

    await fs.mkdir(workspace, { recursive: true });
    const extension = path.extname(video.name || "").toLowerCase() || ".mp4";
    const fullVideoPath = `${sourceVideoPath}${extension}`;
    const buffer = Buffer.from(await video.arrayBuffer());
    await fs.writeFile(fullVideoPath, buffer);

    const coarseFrames = await extractFrames({
      sourceVideoPath: fullVideoPath,
      outputDir: coarseFramesDir,
      fps: COARSE_SCAN_FPS,
    });

    if (coarseFrames.length < 2) {
      return Response.json(
        { error: "Could not analyze this video. Try another file." },
        { status: 400 }
      );
    }

    let detector: Detector;
    try {
      detector = await getDetector();
    } catch (error) {
      return Response.json(
        {
          error:
              error instanceof Error
                ? error.message
              : "Person detector could not be loaded.",
        },
        { status: 503 }
      );
    }

    const coarseResult = await collectFlaggedWindows(
      coarseFrames,
      detector,
      PERSON_SCORE_THRESHOLD,
      {
        minEventSeconds: MIN_EVENT_SECONDS,
        minEventFrames: MIN_EVENT_FRAMES,
        minActivationFrames: MIN_ACTIVATION_FRAMES,
        maxGapSeconds: COARSE_GAP_SECONDS,
        reason: "Person detected during the coarse scan.",
      }
    );

    const coarseWindows = mergeFlaggedWindows(coarseResult.windows, WINDOW_MERGE_GAP_SECONDS);
    const refinedWindows: FlaggedEvent[] = [];
    let refinedFramesAnalyzed = 0;

    for (const [index, window] of coarseWindows.entries()) {
      const refineStart = Math.max(0, window.startSeconds - REFINEMENT_PADDING_SECONDS);
      const refineEnd = window.endSeconds + REFINEMENT_PADDING_SECONDS;
      const refineDuration = Math.max(0.75, refineEnd - refineStart);
      const refineFrames = await extractFrames({
        sourceVideoPath: fullVideoPath,
        outputDir: path.join(refineRootDir, `window-${String(index + 1).padStart(3, "0")}`),
        fps: REFINEMENT_FPS,
        seekStartSeconds: refineStart,
        durationSeconds: refineDuration,
      });

      refinedFramesAnalyzed += refineFrames.length;
      if (refineFrames.length < 2) {
        continue;
      }

      const refinedResult = await collectFlaggedWindows(
        refineFrames,
        detector,
        PERSON_SCORE_THRESHOLD,
        {
          minEventSeconds: MIN_EVENT_SECONDS,
          minEventFrames: MIN_EVENT_FRAMES,
          minActivationFrames: MIN_ACTIVATION_FRAMES,
          maxGapSeconds: REFINEMENT_GAP_SECONDS,
          reason: "Person detected during the refinement scan.",
        }
      );

      refinedWindows.push(...refinedResult.windows);
    }

    const flaggedEvents = mergeFlaggedWindows(
      [...coarseWindows, ...refinedWindows],
      WINDOW_MERGE_GAP_SECONDS
    );
    const analyzedFrames = coarseFrames.length + refinedFramesAnalyzed;

    return Response.json({
      sourceFile: video.name,
      sampleFps: COARSE_SCAN_FPS,
      refinementFps: REFINEMENT_FPS,
      analyzedFrames,
      estimatedDurationSeconds: Number((coarseFrames.length / COARSE_SCAN_FPS).toFixed(2)),
      personFrameRatio: Number((coarseResult.personFrameCount / coarseFrames.length).toFixed(2)),
      detectionModel: DETECTION_MODEL_LABEL,
      flaggedEvents,
      note:
        "This MVP follows a coarse scan, refinement pass, and timestamp flagging pipeline. Each row shows a possible intrusion window rather than an exact instant.",
    });
  } catch (error) {
    return Response.json(
      {
        error:
          error instanceof Error
            ? error.message
            : "Unexpected error during video analysis.",
      },
      { status: 500 }
    );
  } finally {
    await fs.rm(workspace, { recursive: true, force: true }).catch(() => undefined);
  }
}
