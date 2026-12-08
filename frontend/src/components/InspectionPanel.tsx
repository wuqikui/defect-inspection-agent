import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, api } from '../api/client'
import type { InspectionJob } from '../types'
import ResultView from './ResultView'

interface Props {
  /** 冲突被解决后通知父组件刷新角标 */
  onConflictSolved: () => void | Promise<void>
}

export default function InspectionPanel({ onConflictSolved }: Props) {
  const [job, setJob] = useState<InspectionJob | null>(null)
  const [activeJobId, setActiveJobId] = useState<string | null>(null)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (!activeJobId) return
    const controller = new AbortController()
    const { signal } = controller
    let timer: number | undefined
    let delay = 1500
    const tick = async () => {
      try {
        const next = await api.getJob(activeJobId, signal)
        if (signal.aborted) return
        setJob(next)
        delay = 1500
        if (next.status !== 'processing') {
          setActiveJobId(null)
          void onConflictSolved()
          return
        }
      } catch (e) {
        if (signal.aborted) return
        if (e instanceof ApiError && e.status === 404) {
          setError(e.message)
          setActiveJobId(null)
          return
        }
        delay = Math.min(delay * 2, 6000)
      }
      timer = window.setTimeout(tick, delay)
    }
    void tick()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [activeJobId, onConflictSolved])

  const upload = useCallback(
    async (file: File) => {
      if (uploading || activeJobId) return
      setUploading(true)
      setError('')
      setJob(null)
      try {
        // 限制前端预校验，减少无效上传
        const created = await api.startDetection(file)
        setActiveJobId(created.job_id)
      } catch (e) {
        if (e instanceof ApiError) {
          setError(e.message)
        } else {
          setError('检测任务创建失败，请确认后端服务可用')
        }
      } finally {
        setUploading(false)
        if (inputRef.current) inputRef.current.value = ''
      }
    },
    [activeJobId, uploading],
  )

  const processing = activeJobId !== null

  return (
    <>
      <section className="panel">
        <h2>工业图片缺陷检测</h2>
        <p className="desc">
          单次上传一张工业产品图片（JPG/PNG/BMP/TIFF/WEBP，≤100MB）。
          检测结果将标注在原图上，供质检人员复核。
        </p>

        {error && <div className="alert error">{error}</div>}

        <div
          className={`uploader ${dragOver ? 'dragover' : ''}`}
          style={processing ? { pointerEvents: 'none', opacity: 0.6 } : undefined}
          onClick={() => !uploading && inputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            const f = e.dataTransfer.files?.[0]
            if (f) upload(f)
          }}
        >
          <div className="big">
            {processing ? '检测进行中…' : '点击选择 或 拖拽待测图片到此处'}
          </div>
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            hidden
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) upload(f)
            }}
          />
        </div>

        {job && processing && (
          <div style={{ marginTop: 16 }}>
            <div className="row">
              <strong>
                {job.image_name}（{job.width} × {job.height}）
              </strong>
              <span className="spacer" />
              <span className="mono">{job.progress}%</span>
            </div>
            <div className="progress-wrap">
              <div className="progress-bar" style={{ width: `${job.progress}%` }} />
            </div>
            <div className="progress-text">{job.stage}</div>
          </div>
        )}

        {job?.status === 'failed' && (
          <div className="alert error" style={{ marginTop: 14 }}>
            检测失败：{job.error_message || '未知错误'}
            <div style={{ marginTop: 6 }}>
              <button className="btn sm" onClick={() => setJob(null)}>
                重新上传
              </button>
            </div>
          </div>
        )}
      </section>

      {job?.status === 'completed' && <ResultView job={job} />}
    </>
  )
}
