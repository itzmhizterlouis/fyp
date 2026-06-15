import { promises as fs } from "node:fs";
import os from "node:os";
import path from "node:path";

import { Jimp, ResizeStrategy } from "jimp";
import * as ort from "onnxruntime-node";

export type Detection = {
  label: string;
  score: number;
  box: {
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  };
};

export type Detector = (
  imagePath: string,
  options?: {
    threshold?: number;
  }
) => Promise<Detection[]>;

const MODEL_ID = "onnx-community/yolov10n";
const MODEL_URL = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx/model.onnx`;
const CACHE_DIR = path.join(os.tmpdir(), "intruder-flagger-model-cache", "yolov10n");
const MODEL_PATH = path.join(CACHE_DIR, "model.onnx");
const INPUT_SIZE = 640;

const COCO_LABELS = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "airplane",
  "bus",
  "train",
  "truck",
  "boat",
  "traffic light",
  "fire hydrant",
  "stop sign",
  "parking meter",
  "bench",
  "bird",
  "cat",
  "dog",
  "horse",
  "sheep",
  "cow",
  "elephant",
  "bear",
  "zebra",
  "giraffe",
  "backpack",
  "umbrella",
  "handbag",
  "tie",
  "suitcase",
  "frisbee",
  "skis",
  "snowboard",
  "sports ball",
  "kite",
  "baseball bat",
  "baseball glove",
  "skateboard",
  "surfboard",
  "tennis racket",
  "bottle",
  "wine glass",
  "cup",
  "fork",
  "knife",
  "spoon",
  "bowl",
  "banana",
  "apple",
  "sandwich",
  "orange",
  "broccoli",
  "carrot",
  "hot dog",
  "pizza",
  "donut",
  "cake",
  "chair",
  "couch",
  "potted plant",
  "bed",
  "dining table",
  "toilet",
  "tv",
  "laptop",
  "mouse",
  "remote",
  "keyboard",
  "cell phone",
  "microwave",
  "oven",
  "toaster",
  "sink",
  "refrigerator",
  "book",
  "clock",
  "vase",
  "scissors",
  "teddy bear",
  "hair drier",
  "toothbrush",
] as const;

const PERSON_LABEL = "person";

let detectorPromise: Promise<Detector> | null = null;
let sessionPromise: Promise<ort.InferenceSession> | null = null;

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

async function ensureDirectory(filePath: string) {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
}

async function downloadFile(url: string, filePath: string) {
  const response = await fetch(url, {
    headers: {
      "user-agent": "intruder-flagger/1.0",
    },
  });

  if (!response.ok || !response.body) {
    throw new Error(`Failed to download detector assets from ${url}.`);
  }

  const tempPath = `${filePath}.download-${process.pid}`;
  const buffer = Buffer.from(await response.arrayBuffer());
  await fs.writeFile(tempPath, buffer);
  await fs.rename(tempPath, filePath);
}

async function ensureCachedFile(url: string, filePath: string) {
  try {
    const stats = await fs.stat(filePath);
    if (stats.size > 0) {
      return filePath;
    }
  } catch {
    // Download below.
  }

  await ensureDirectory(filePath);
  await downloadFile(url, filePath);
  return filePath;
}

async function getSession(): Promise<ort.InferenceSession> {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const modelPath = await ensureCachedFile(MODEL_URL, MODEL_PATH);
      return ort.InferenceSession.create(modelPath, {
        executionProviders: ["cpu"],
      });
    })().catch((error) => {
      sessionPromise = null;
      throw error;
    });
  }

  return sessionPromise;
}

async function loadImageTensor(imagePath: string) {
  const sourceImage = await Jimp.read(imagePath);
  const originalWidth = sourceImage.bitmap.width;
  const originalHeight = sourceImage.bitmap.height;

  if (originalWidth <= 0 || originalHeight <= 0) {
    throw new Error(`Could not read image dimensions for ${path.basename(imagePath)}.`);
  }

  const resized = sourceImage
    .clone()
    .scaleToFit({
      w: INPUT_SIZE,
      h: INPUT_SIZE,
      mode: ResizeStrategy.BILINEAR,
    });

  const resizedWidth = resized.bitmap.width;
  const resizedHeight = resized.bitmap.height;
  const canvas = new Jimp({
    width: INPUT_SIZE,
    height: INPUT_SIZE,
    color: 0x000000ff,
  });

  canvas.composite(resized, 0, 0);

  const tensorData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);
  const { data } = canvas.bitmap;
  const planeSize = INPUT_SIZE * INPUT_SIZE;

  for (let index = 0; index < planeSize; index += 1) {
    const pixelIndex = index * 4;
    tensorData[index] = data[pixelIndex] / 255;
    tensorData[planeSize + index] = data[pixelIndex + 1] / 255;
    tensorData[planeSize * 2 + index] = data[pixelIndex + 2] / 255;
  }

  return {
    originalWidth,
    originalHeight,
    resizedWidth,
    resizedHeight,
    tensor: new ort.Tensor("float32", tensorData, [1, 3, INPUT_SIZE, INPUT_SIZE]),
  };
}

function getLabelForClassId(classId: number) {
  return COCO_LABELS[classId] ?? `class-${classId}`;
}

function toPredictionRows(output: ort.Tensor): number[][] {
  const dims = output.dims.map((value) => Number(value));
  const data = output.data as ArrayLike<number>;

  if (dims.length === 3) {
    const [, rowCount, columnCount] = dims;
    const rows: number[][] = [];

    for (let rowIndex = 0; rowIndex < rowCount; rowIndex += 1) {
      const baseIndex = rowIndex * columnCount;
      rows.push([
        Number(data[baseIndex] ?? 0),
        Number(data[baseIndex + 1] ?? 0),
        Number(data[baseIndex + 2] ?? 0),
        Number(data[baseIndex + 3] ?? 0),
        Number(data[baseIndex + 4] ?? 0),
        Number(data[baseIndex + 5] ?? 0),
      ]);
    }

    return rows;
  }

  if (dims.length === 2) {
    const [rowCount, columnCount] = dims;
    const rows: number[][] = [];

    for (let rowIndex = 0; rowIndex < rowCount; rowIndex += 1) {
      const baseIndex = rowIndex * columnCount;
      rows.push([
        Number(data[baseIndex] ?? 0),
        Number(data[baseIndex + 1] ?? 0),
        Number(data[baseIndex + 2] ?? 0),
        Number(data[baseIndex + 3] ?? 0),
        Number(data[baseIndex + 4] ?? 0),
        Number(data[baseIndex + 5] ?? 0),
      ]);
    }

    return rows;
  }

  throw new Error(`Unsupported detector output shape: [${dims.join(", ")}].`);
}

async function buildDetector(): Promise<Detector> {
  const session = await getSession();
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];

  return async (imagePath: string, options = {}) => {
    const threshold = options.threshold ?? 0.35;
    const { originalWidth, originalHeight, resizedWidth, resizedHeight, tensor } =
      await loadImageTensor(imagePath);

    const feeds: Record<string, ort.Tensor> = {
      [inputName]: tensor,
    };

    const outputs = await session.run(feeds);
    const outputTensor = outputs[outputName];
    if (!outputTensor) {
      throw new Error("Detector did not return the expected output tensor.");
    }

    const xScale = originalWidth / resizedWidth;
    const yScale = originalHeight / resizedHeight;
    const predictions: Detection[] = [];

    for (const row of toPredictionRows(outputTensor)) {
      const [xmin, ymin, xmax, ymax, scoreValue, classIdValue] = row;
      if (!Number.isFinite(scoreValue) || scoreValue < threshold) {
        continue;
      }

      const classId = Math.max(0, Math.round(classIdValue));
      const label = getLabelForClassId(classId);
      const x1 = clamp(Math.min(xmin, xmax) * xScale, 0, originalWidth);
      const y1 = clamp(Math.min(ymin, ymax) * yScale, 0, originalHeight);
      const x2 = clamp(Math.max(xmin, xmax) * xScale, 0, originalWidth);
      const y2 = clamp(Math.max(ymin, ymax) * yScale, 0, originalHeight);

      predictions.push({
        label,
        score: scoreValue,
        box: { x1, y1, x2, y2 },
      });
    }

    return predictions;
  };
}

export async function getYoloV10Detector(): Promise<Detector> {
  if (!detectorPromise) {
    detectorPromise = buildDetector().catch((error) => {
      detectorPromise = null;
      throw error;
    });
  }

  return detectorPromise;
}
