import { useEffect, useRef, useState } from 'react'

const CANVAS_SIZE = 280
const STROKE_WIDTH = 20

export default function App() {
  const canvasRef = useRef(null)
  const drawing = useRef(false)
  const previewUrl = useRef('')
  const [uploaded, setUploaded] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [info, setInfo] = useState(null)

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
    ctx.lineWidth = STROKE_WIDTH
    ctx.lineCap = 'round'
    ctx.lineJoin = 'round'
    ctx.strokeStyle = '#111827'

    fetch('/api/info')
      .then((response) => (response.ok ? response.json() : null))
      .then(setInfo)
      .catch(() => setInfo(null))
  }, [])

  function point(event) {
    const rect = canvasRef.current.getBoundingClientRect()
    return {
      x: ((event.clientX - rect.left) / rect.width) * CANVAS_SIZE,
      y: ((event.clientY - rect.top) / rect.height) * CANVAS_SIZE,
    }
  }

  function startDrawing(event) {
    event.preventDefault()
    drawing.current = true
    clearUploaded()
    setResult(null)
    setError('')
    const ctx = canvasRef.current.getContext('2d')
    const { x, y } = point(event)
    ctx.beginPath()
    ctx.moveTo(x, y)
    canvasRef.current.setPointerCapture?.(event.pointerId)
  }

  function draw(event) {
    if (!drawing.current) return
    event.preventDefault()
    const ctx = canvasRef.current.getContext('2d')
    const { x, y } = point(event)
    ctx.lineTo(x, y)
    ctx.stroke()
  }

  function stopDrawing() {
    drawing.current = false
  }

  function clearUploaded() {
    if (previewUrl.current) {
      URL.revokeObjectURL(previewUrl.current)
      previewUrl.current = ''
    }
    setUploaded(null)
    setPreview('')
  }

  function clearCanvas() {
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE)
    ctx.strokeStyle = '#111827'
    clearUploaded()
    setResult(null)
    setError('')
  }

  function chooseFile(event) {
    const file = event.target.files?.[0]
    if (!file) return
    clearUploaded()
    previewUrl.current = URL.createObjectURL(file)
    setPreview(previewUrl.current)
    setUploaded(file)
    setResult(null)
    setError('')
  }

  async function predict() {
    setLoading(true)
    setError('')
    setResult(null)
    try {
      let blob = uploaded
      if (!blob) {
        blob = await new Promise((resolve) => canvasRef.current.toBlob(resolve, 'image/png'))
      }
      if (!blob) throw new Error('Could not read the drawing')

      const form = new FormData()
      form.append('file', blob, uploaded?.name ?? 'canvas.png')
      const response = await fetch('/api/predict', { method: 'POST', body: form })
      const body = await response.json().catch(() => ({}))
      if (!response.ok) {
        throw new Error(body.detail || `Request failed (${response.status})`)
      }
      setResult(body)
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  const ranked = result
    ? Object.entries(result.probabilities).sort((a, b) => b[1] - a[1]).slice(0, 4)
    : []

  return (
    <main className="page">
      <header>
        <h1>Handwritten Character Recognition</h1>
        <p className="subtitle">
          Draw a character or upload an image.{' '}
          {info
            ? info.digits_only
              ? 'Recognises digits 0-9 only (MNIST).'
              : 'Recognises digits 0-9 and uppercase letters A-Z (MNIST + EMNIST).'
            : 'Digits 0-9 and uppercase letters A-Z when the letters model is loaded.'}
        </p>
      </header>

      <section className="panel">
        <div className="canvas-wrap">
          <canvas
            ref={canvasRef}
            width={CANVAS_SIZE}
            height={CANVAS_SIZE}
            aria-label="Drawing canvas"
            onPointerDown={startDrawing}
            onPointerMove={draw}
            onPointerUp={stopDrawing}
            onPointerLeave={stopDrawing}
            onPointerCancel={stopDrawing}
          />
          {preview && (
            <img className="preview" src={preview} alt="Uploaded preview" />
          )}
        </div>

        <div className="controls">
          <label className="button secondary">
            Upload image
            <input type="file" accept="image/*" onChange={chooseFile} hidden />
          </label>
          <button type="button" className="button secondary" onClick={clearCanvas}>
            Clear
          </button>
          <button type="button" className="button primary" onClick={predict} disabled={loading}>
            {loading ? 'Predicting...' : 'Predict'}
          </button>
        </div>

        {error && <p className="error" role="alert">{error}</p>}

        {result && (
          <div className="result">
            <div className="prediction">
              <span className="digit">{result.label}</span>
              <span className="confidence">
                {(result.confidence * 100).toFixed(1)}% confident
              </span>
            </div>
            <ul className="bars">
              {ranked.map(([label, probability]) => (
                <li key={label}>
                  <span className="bar-label">{label}</span>
                  <span className="bar-track">
                    <span className="bar-fill" style={{ width: `${probability * 100}%` }} />
                  </span>
                  <span className="bar-value">{(probability * 100).toFixed(1)}%</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <footer>
        {info ? (
          <span>
            Model: <strong>{info.model}</strong> · held-out test accuracy{' '}
            <strong>{(info.test_accuracy * 100).toFixed(2)}%</strong> ·{' '}
            {info.classes.length} classes
          </span>
        ) : (
          <span>Backend not reachable. Start it with: uvicorn backend.app:app --port 8001</span>
        )}
      </footer>
    </main>
  )
}
