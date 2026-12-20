import { useEffect, useRef, useState } from 'react'
import { detectInBrowser } from './yolo'
import './App.css'

const MAX_UPLOAD_BYTES = 10 * 1024 * 1024
const IMAGE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp', 'image/bmp'])

const COLORS = {
  missing_hole: '#2563eb', mouse_bite: '#d97706', open_circuit: '#dc2626',
  short: '#9333ea', spur: '#0d9488', spurious_copper: '#c026d3',
}
const NAMES = {
  missing_hole: 'Missing hole', mouse_bite: 'Mouse bite', open_circuit: 'Open circuit',
  short: 'Short', spur: 'Spur', spurious_copper: 'Spurious copper',
}

function getClassName(className) {
  return NAMES[className] || className.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export default function App() {
  const canvasRef = useRef(null)
  const inputRef = useRef(null)
  const nextPhotoId = useRef(0)
  const requestId = useRef(0)
  const objectUrls = useRef(new Set())
  const [photos, setPhotos] = useState([])
  const [selectedPhotoId, setSelectedPhotoId] = useState(null)
  const [hidden, setHidden] = useState(new Set())
  const [hl, setHl] = useState(-1)
  const [conf, setConf] = useState(0.25)
  const [loading, setLoading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const photo = photos.find((item) => item.id === selectedPhotoId)
  const img = photo?.img
  const dets = photo?.detections || []

  useEffect(() => () => {
    objectUrls.current.forEach((url) => URL.revokeObjectURL(url))
  }, [])

  // draw image + boxes whenever something changes
  useEffect(() => {
    if (!img) return
    const cv = canvasRef.current
    cv.width = img.naturalWidth
    cv.height = img.naturalHeight
    const ctx = cv.getContext('2d')
    ctx.drawImage(img, 0, 0)
    const s = Math.max(cv.width, cv.height) / 900
    ctx.font = `600 ${Math.round(14 * s + 6)}px sans-serif`
    dets.forEach((d, i) => {
      if (hidden.has(d.class)) return
      const [x1, y1, x2, y2] = d.box
      const c = COLORS[d.class] || '#fff'
      ctx.strokeStyle = c
      ctx.lineWidth = (i === hl ? 2 : 1) * Math.max(2, 2.5 * s)
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1)
      const label = `${getClassName(d.class)} ${Math.round(d.confidence * 100)}%`
      const tw = ctx.measureText(label).width + 10 * s
      const th = 20 * s + 6
      const ty = y1 - th < 0 ? y1 : y1 - th
      ctx.fillStyle = c
      ctx.fillRect(x1, ty, tw, th)
      ctx.fillStyle = '#fff'
      ctx.fillText(label, x1 + 5 * s, ty + th - 6 * s - 2)
    })
  }, [img, dets, hidden, hl])

  async function detectPhotos(items, c, runId) {
    const readyPhotos = items.filter((item) => item.img && item.file)
    if (!readyPhotos.length) {
      setLoading(false)
      return
    }
    setLoading(true)
    setPhotos((current) => current.map((item) => (
      readyPhotos.some((ready) => ready.id === item.id)
        ? { ...item, status: 'queued', error: '' }
        : item
    )))

    for (const item of readyPhotos) {
      if (requestId.current !== runId) return
      setPhotos((current) => current.map((entry) => (
        entry.id === item.id ? { ...entry, status: 'loading', error: '' } : entry
      )))
      try {
        const detections = await detectInBrowser(item.img, c)
        setPhotos((current) => current.map((entry) => (
          entry.id === item.id
            ? { ...entry, detections, status: 'done', error: '' }
            : entry
        )))
      } catch (e) {
        setPhotos((current) => current.map((entry) => (
          entry.id === item.id
            ? {
              ...entry,
              status: 'error',
              error: `Detection failed: ${e.message}. Make sure public/models/best.onnx is available.`,
            }
            : entry
        )))
      }
    }
    if (requestId.current === runId) setLoading(false)
  }

  async function loadFiles(fileList) {
    const selectedFiles = Array.from(fileList || [])
    if (!selectedFiles.length) return

    const runId = ++requestId.current
    setLoading(true)
    objectUrls.current.forEach((url) => URL.revokeObjectURL(url))
    objectUrls.current.clear()
    const loadedPhotos = await Promise.all(selectedFiles.map((file) => new Promise((resolve) => {
      const id = nextPhotoId.current++
      if (!IMAGE_TYPES.has(file.type)) {
        resolve({ id, file, img: null, detections: null, status: 'error', error: 'Unsupported image type.' })
        return
      }
      if (file.size > MAX_UPLOAD_BYTES) {
        resolve({ id, file, img: null, detections: null, status: 'error', error: 'Image is larger than 10 MB.' })
        return
      }
      const url = URL.createObjectURL(file)
      objectUrls.current.add(url)
      const image = new Image()
      image.onload = () => resolve({ id, file, img: image, url, detections: null, status: 'queued', error: '' })
      image.onerror = () => {
        URL.revokeObjectURL(url)
        objectUrls.current.delete(url)
        resolve({ id, file, img: null, detections: null, status: 'error', error: 'Could not read this image.' })
      }
      image.src = url
    })))

    if (requestId.current !== runId) return
    setPhotos(loadedPhotos)
    const firstPhoto = loadedPhotos.find((item) => item.img) || loadedPhotos[0]
    setSelectedPhotoId(firstPhoto?.id ?? null)
    setHidden(new Set())
    setHl(-1)
    await detectPhotos(loadedPhotos, conf, runId)
  }

  function toggle(k) {
    const next = new Set(hidden)
    next.has(k) ? next.delete(k) : next.add(k)
    setHidden(next)
  }

  const counts = {}
  dets.forEach((d) => { counts[d.class] = (counts[d.class] || 0) + 1 })

  return (
    <>
      <header className="top">
        <h1>PCB Defect Inspector</h1>
        <p>Upload a board photo. The model marks each defect and names its type, so you can decide pass or fail at a glance.</p>
      </header>

      <main className="layout">
        <section className="panel">
          {!photos.length && (
            <div
              className={`drop ${dragging ? 'over' : ''}`}
              tabIndex={0}
              role="button"
              onClick={() => inputRef.current.click()}
              onKeyDown={(e) => (e.key === 'Enter' || e.key === ' ') && inputRef.current.click()}
              onDragOver={(e) => { e.preventDefault(); setDragging(true) }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => { e.preventDefault(); setDragging(false); loadFiles(e.dataTransfer.files) }}
            >
              <div><b>Drop PCB images here</b><br />or click to choose multiple images</div>
            </div>
          )}
          {img && <canvas ref={canvasRef} className="canvas" />}
          {photos.length > 0 && (
            <div className="photo-list" aria-label="Selected photos">
              {photos.map((item) => (
                <button
                  type="button"
                  key={item.id}
                  className={`photo-item ${item.id === selectedPhotoId ? 'selected' : ''}`}
                  aria-pressed={item.id === selectedPhotoId}
                  onClick={() => { setSelectedPhotoId(item.id); setHidden(new Set()); setHl(-1) }}
                >
                  {item.img && <img src={item.url} alt="" />}
                  <span className="photo-name">{item.file.name}</span>
                  <span className={`photo-status ${item.status}`}>{item.status}</span>
                </button>
              ))}
            </div>
          )}
          <input ref={inputRef} type="file" accept="image/jpeg,image/png,image/webp,image/bmp" multiple hidden onChange={(e) => { loadFiles(e.target.files); e.target.value = '' }} />

          <div className="bar">
            <label htmlFor="conf">Confidence threshold: {conf.toFixed(2)}</label>
            <input
              id="conf" type="range" min="0.05" max="0.9" step="0.05" value={conf} disabled={loading}
              onChange={(e) => setConf(+e.target.value)}
              onMouseUp={() => detectPhotos(photos, conf, ++requestId.current)}
              onTouchEnd={() => detectPhotos(photos, conf, ++requestId.current)}
              onKeyUp={() => detectPhotos(photos, conf, ++requestId.current)}
            />
            <button onClick={() => detectPhotos(photos, conf, ++requestId.current)} disabled={!photos.some((item) => item.img) || loading}>
              {loading ? 'Checking…' : 'Detect defects'}
            </button>
            {photos.length > 0 && <button className="ghost" onClick={() => inputRef.current.click()}>Choose photos</button>}
          </div>
          {photo?.error && <div className="msg" role="alert">{photo.error}</div>}
        </section>

        <aside className="panel">
          <h2>Result</h2>
          {photo && <p className="result-file">{photo.file.name}</p>}
          <p className={`verdict ${!img || photo?.status !== 'done' ? '' : dets.length ? 'fail' : 'pass'}`}>
            {!img ? 'No image checked yet.' : photo.status === 'loading' || photo.status === 'queued'
              ? 'Checking image…'
              : photo.status === 'error' ? 'Could not check this image.'
                : dets.length
              ? `${dets.length} defect${dets.length > 1 ? 's' : ''} found`
              : 'No defects found at this threshold'}
          </p>

          <div className="chips">
            {Object.keys(counts).map((k) => (
              <button
                key={k}
                className={`chip ${hidden.has(k) ? 'off' : ''}`}
                style={{ '--c': COLORS[k] || '#64748b' }}
                aria-pressed={!hidden.has(k)}
                title="Show or hide this defect type"
                onClick={() => toggle(k)}
              >
                <i />{getClassName(k)}<span>{counts[k]}</span>
              </button>
            ))}
          </div>

          <table>
            <thead><tr><th>Defect</th><th>Confidence</th></tr></thead>
            <tbody>
              {dets.length === 0 && (
                <tr><td colSpan="2" className="empty">{photo?.status === 'done' ? 'No defects detected.' : 'Detections will be listed here.'}</td></tr>
              )}
              {dets.map((d, i) => hidden.has(d.class) ? null : (
                <tr
                  key={i}
                  className={`row ${i === hl ? 'hl' : ''}`}
                  onMouseEnter={() => setHl(i)}
                  onMouseLeave={() => setHl(-1)}
                >
                  <td><span className="dot" style={{ background: COLORS[d.class] || '#64748b' }} />{getClassName(d.class)}</td>
                  <td>
                    <span className="bw"><u style={{ width: `${d.confidence * 100}%` }} /></span>{' '}
                    {(d.confidence * 100).toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </aside>
      </main>
    </>
  )
}