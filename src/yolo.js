import * as ort from 'onnxruntime-web'

const IMGSZ = 640
const CLASSES = [
  'missing_hole',
  'mouse_bite',
  'open_circuit',
  'short',
  'spur',
  'spurious_copper',
]

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/'

let sessionPromise = null
function getSession() {
  if (!sessionPromise) {
    const modelUrl = `${import.meta.env.BASE_URL}models/best.onnx`
    sessionPromise = ort.InferenceSession.create(modelUrl, {
      executionProviders: ['wasm'],
    })
  }
  return sessionPromise
}

function iou(a, b) {
  const x1 = Math.max(a[0], b[0])
  const y1 = Math.max(a[1], b[1])
  const x2 = Math.min(a[2], b[2])
  const y2 = Math.min(a[3], b[3])
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1)
  const areaA = (a[2] - a[0]) * (a[3] - a[1])
  const areaB = (b[2] - b[0]) * (b[3] - b[1])
  return inter / (areaA + areaB - inter + 1e-6)
}

function nms(boxes, iouThresh = 0.45) {
  boxes.sort((a, b) => b.confidence - a.confidence)
  const keep = []
  while (boxes.length) {
    const best = boxes.shift()
    keep.push(best)
    boxes = boxes.filter(
      (b) => b.class !== best.class || iou(best.box, b.box) < iouThresh
    )
  }
  return keep
}

export async function detectInBrowser(imgElement, confThresh = 0.25) {
  const session = await getSession()

  const canvas = document.createElement('canvas')
  canvas.width = IMGSZ
  canvas.height = IMGSZ
  const ctx = canvas.getContext('2d')
  ctx.drawImage(imgElement, 0, 0, IMGSZ, IMGSZ)
  const { data } = ctx.getImageData(0, 0, IMGSZ, IMGSZ)

  const size = IMGSZ * IMGSZ
  const input = new Float32Array(3 * size)
  for (let i = 0; i < size; i++) {
    input[i] = data[i * 4] / 255
    input[size + i] = data[i * 4 + 1] / 255
    input[2 * size + i] = data[i * 4 + 2] / 255
  }

  const tensor = new ort.Tensor('float32', input, [1, 3, IMGSZ, IMGSZ])
  const results = await session.run({ [session.inputNames[0]]: tensor })
  const output = results[session.outputNames[0]]
  const [, rows, cols] = output.dims
  const raw = output.data

  const scaleX = imgElement.naturalWidth / IMGSZ
  const scaleY = imgElement.naturalHeight / IMGSZ
  const candidates = []

  for (let i = 0; i < cols; i++) {
    let bestScore = 0
    let bestClass = -1
    for (let c = 4; c < rows; c++) {
      const score = raw[c * cols + i]
      if (score > bestScore) {
        bestScore = score
        bestClass = c - 4
      }
    }
    if (bestScore < confThresh) continue

    const cx = raw[0 * cols + i]
    const cy = raw[1 * cols + i]
    const w = raw[2 * cols + i]
    const h = raw[3 * cols + i]
    candidates.push({
      class: CLASSES[bestClass] || String(bestClass),
      confidence: Math.round(bestScore * 10000) / 10000,
      box: [
        Math.round((cx - w / 2) * scaleX),
        Math.round((cy - h / 2) * scaleY),
        Math.round((cx + w / 2) * scaleX),
        Math.round((cy + h / 2) * scaleY),
      ],
    })
  }

  return nms(candidates)
}