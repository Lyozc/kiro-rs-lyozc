import { useMemo, useState } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Copy, Download, RefreshCw, ScanText, Trash2 } from 'lucide-react'
import { toast } from 'sonner'
import {
  deleteObservation, getObservation, getObservationConfig, getObservations, setObservationConfig,
  type ObservationConfig, type ObservationSummary,
} from '@/api/traces'
import { useClientKeys } from '@/hooks/use-client-keys'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Switch } from '@/components/ui/switch'
import { PageHeader } from '@/components/console/page-header'
import { ConsoleTable, type ConsoleColumn } from '@/components/console/data-table'

const FEATURE_NAMES: Record<string, string> = {
  streaming: '流式', non_streaming: '非流式', thinking: '思考模式',
  structured_output: '结构化输出', tool_choice: '工具选择', tools: '工具声明',
  web_search: '网页搜索', image: '图片', document: '文档', thinking_replay: '思考回传',
  signature_replay: '签名回传', cache_control: '缓存控制', strict_tool: '严格工具',
  number_fingerprint_candidate: '数字指纹', knowledge_probe_candidate: '知识截止探测',
  identity_probe_candidate: '模型身份探测',
  server_code_execution: '服务端代码执行',
}
const STATES = { running: '处理中', complete: '完成', error: '失败', interrupted: '中断' }
const PREVIEW_CHAR_LIMIT = 200_000
const RECENT_TURNS_LIMIT = 6

function Features({ labels }: Pick<ObservationSummary, 'labels'>) {
  return <div className="flex max-w-md flex-wrap gap-1">{labels.length ? labels.map((label) => (
    <Badge key={label.name} variant={label.heuristic ? 'warning' : 'secondary'}>
      {FEATURE_NAMES[label.name] ?? label.name}{label.heuristic ? '（推测）' : ''}
    </Badge>
  )) : <span className="text-muted-foreground">未识别特征</span>}</div>
}

function pretty(body: string) {
  try { return JSON.stringify(JSON.parse(body), null, 2) }
  catch { return body }
}

function clipText(text: string, maxChars: number) {
  if (text.length <= maxChars) return text
  return `${text.slice(0, maxChars)}\n…（已折叠，共 ${text.length.toLocaleString()} 字符）`
}

function summarizeContent(content: unknown): string {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) {
    if (content && typeof content === 'object') return JSON.stringify(content)
    return ''
  }
  const parts: string[] = []
  for (const item of content) {
    if (typeof item === 'string') {
      parts.push(item)
      continue
    }
    if (!item || typeof item !== 'object') continue
    const block = item as Record<string, unknown>
    const kind = typeof block.type === 'string' ? block.type : ''
    if ((kind === 'text' || kind === 'input_text' || kind === 'output_text') && typeof block.text === 'string') {
      parts.push(block.text)
    } else if (kind === 'tool_use' || kind === 'function_call') {
      const name = typeof block.name === 'string' ? block.name : 'unknown'
      const rawInput = block.input ?? block.arguments
      const inputStr = typeof rawInput === 'string' ? rawInput : JSON.stringify(rawInput ?? {})
      parts.push(`[tool_use ${name}] ${clipText(inputStr, 400)}`)
    } else if (kind === 'tool_result' || kind === 'function_call_output') {
      const inner = summarizeContent(block.content ?? block.output)
      parts.push(`[tool_result] ${clipText(inner, 600)}`)
    } else if (kind === 'thinking') {
      const t = typeof block.thinking === 'string' ? block.thinking : ''
      parts.push(`[thinking ${t.length} chars] ${clipText(t, 240)}`)
    } else if (kind === 'image' || kind === 'image_url' || kind === 'input_image') {
      parts.push('[image]')
    } else if (kind === 'document' || kind === 'file' || kind === 'input_file') {
      parts.push('[document]')
    } else if (kind) {
      parts.push(`[${kind}]`)
    }
  }
  return parts.join('\n')
}

interface ParsedConversation {
  systemChars: number
  systemPreview: string
  totalTurns: number
  recentTurns: { index: number; role: string; text: string }[]
}

function parseConversationPreview(requestBody: string): ParsedConversation | null {
  try {
    const parsed = JSON.parse(requestBody) as Record<string, unknown>
    const rawSystem = parsed.system ?? parsed.instructions
    const systemText = summarizeContent(rawSystem)
    const rawList = Array.isArray(parsed.messages)
      ? parsed.messages
      : Array.isArray(parsed.input)
        ? parsed.input
        : typeof parsed.input === 'string'
          ? [{ role: 'user', content: parsed.input }]
          : []
    const totalTurns = rawList.length
    const start = Math.max(0, totalTurns - RECENT_TURNS_LIMIT)
    const recentTurns = rawList.slice(start).map((item, offset) => {
      const msg = (item && typeof item === 'object' ? item : {}) as Record<string, unknown>
      const role = typeof msg.role === 'string'
        ? msg.role
        : typeof msg.type === 'string'
          ? msg.type
          : 'item'
      const text = summarizeContent(msg.content ?? msg.output ?? msg.arguments ?? msg)
      return { index: start + offset + 1, role, text }
    })
    return {
      systemChars: systemText.length,
      systemPreview: clipText(systemText, 1200),
      totalTurns,
      recentTurns,
    }
  } catch {
    return null
  }
}

function Detail({ id, hasRefusal }: { id: string; hasRefusal: boolean }) {
  const client = useQueryClient()
  const [tab, setTab] = useState<'diagnosis' | 'request' | 'response'>(hasRefusal ? 'diagnosis' : 'request')
  const [showFullBody, setShowFullBody] = useState(false)
  const { data, isLoading, isError, refetch } = useQuery({
    queryKey: ['observation-detail', id], queryFn: () => getObservation(id),
    refetchInterval: (query) => query.state.data?.state === 'running' ? 2000 : false,
  })
  const remove = useMutation({
    mutationFn: () => deleteObservation(id),
    onSuccess: () => {
      toast.success('已删除该条观察记录')
      client.invalidateQueries({ queryKey: ['observations'] })
      client.removeQueries({ queryKey: ['observation-detail', id] })
    },
    onError: () => toast.error('删除失败，请重试'),
  })
  const conversation = useMemo(
    () => (data?.requestBody ? parseConversationPreview(data.requestBody) : null),
    [data?.requestBody],
  )
  if (isLoading) return <div className="p-5 text-sm text-muted-foreground">正在读取内容…</div>
  if (isError || !data) return <div className="p-5 text-sm">读取失败或记录已过期。<Button variant="link" onClick={() => refetch()}>重试</Button></div>
  const activeTab = !data.refusal && tab === 'diagnosis' ? 'request' : tab
  const diag = data.refusalDiagnostics
  const isRequest = activeTab === 'request'
  const rawBody = isRequest ? data.requestBody : data.responseBody
  const formattedBody = activeTab === 'diagnosis' ? '' : (rawBody.length > PREVIEW_CHAR_LIMIT && !showFullBody ? rawBody : pretty(rawBody))
  const isLargeFolded = activeTab !== 'diagnosis' && !showFullBody && formattedBody.length > PREVIEW_CHAR_LIMIT
  const renderedBody = isLargeFolded
    ? `${formattedBody.slice(0, 80_000)}\n\n... [页面预览已折叠中间 ${(formattedBody.length - 200_000).toLocaleString()} 字符，点击上方「展开全部」或「导出」查看完整原文] ...\n\n${formattedBody.slice(-120_000)}`
    : formattedBody
  const truncated = isRequest ? data.requestTruncated : data.responseTruncated
  const redactedMediaCount = diag?.redactedMediaCount ?? data.refusal?.redactedMediaCount ?? 0
  const download = () => {
    const link = document.createElement('a')
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    link.href = url
    link.download = `observation-${id}.json`
    link.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 0)
  }
  const copyContent = async () => {
    const target = activeTab === 'diagnosis'
      ? JSON.stringify({ refusal: data.refusal, refusalDiagnostics: diag, recentTurns: conversation?.recentTurns }, null, 2)
      : rawBody
    try { await navigator.clipboard.writeText(target); toast.success('已复制内容') }
    catch { toast.error('复制失败，请手动选择文本') }
  }
  const handleDelete = () => {
    if (!window.confirm('确认删除这条内容观察记录？删除后无法恢复。')) return
    remove.mutate()
  }
  return <div className="space-y-3 bg-muted/20 p-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap gap-1">
        {data.refusal && <Button size="sm" variant={activeTab === 'diagnosis' ? 'secondary' : 'ghost'} onClick={() => setTab('diagnosis')}>拒答诊断</Button>}
        <Button size="sm" variant={activeTab === 'request' ? 'secondary' : 'ghost'} onClick={() => { setTab('request'); setShowFullBody(false) }}>原始请求</Button>
        <Button size="sm" variant={activeTab === 'response' ? 'secondary' : 'ghost'} onClick={() => { setTab('response'); setShowFullBody(false) }}>响应 / SSE</Button>
      </div>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" variant="outline" onClick={copyContent}><Copy className="mr-1 h-3.5 w-3.5" />复制</Button>
        <Button size="sm" variant="outline" onClick={download}><Download className="mr-1 h-3.5 w-3.5" />导出</Button>
        <Button size="sm" variant="outline" className="text-destructive hover:text-destructive" disabled={remove.isPending} onClick={handleDelete}>
          <Trash2 className="mr-1 h-3.5 w-3.5" />删除
        </Button>
      </div>
    </div>
    <div className="flex flex-wrap gap-3 text-xs text-muted-foreground">
      <span>{data.path}</span><span>HTTP {data.statusCode ?? '等待响应'}</span>
      <span>{data.contentType ?? '—'}</span><span>{STATES[data.state]}</span>
      <span>请求 {data.requestBytes.toLocaleString()} B / 响应 {data.responseBytes.toLocaleString()} B</span>
      {diag?.storedRequestBytes != null && diag.storedRequestBytes !== data.requestBytes && (
        <span>已存文本 {diag.storedRequestBytes.toLocaleString()} B</span>
      )}
    </div>
    {data.refusal && <div className="space-y-1 rounded-md border bg-background p-3 text-xs">
      <div className="flex flex-wrap items-center gap-2">
        <p className="font-medium">上游拒答 · {data.refusal.detail}</p>
        {redactedMediaCount > 0 && <Badge variant="secondary">已省略 {redactedMediaCount} 处媒体 base64</Badge>}
        {(data.refusal.upstreamThinkingChars ?? 0) > 0 && (
          <Badge variant="secondary">上游思考 {data.refusal.upstreamThinkingChars?.toLocaleString()} 字</Badge>
        )}
      </div>
      <div className="flex flex-wrap gap-x-3 gap-y-1 text-muted-foreground">
        <span className="break-all">追踪 ID {data.refusal.traceId}</span>
        {data.refusal.credentialId != null && <span>凭证 #{data.refusal.credentialId}</span>}
        {data.refusal.endpoint && <span>端点 {data.refusal.endpoint}</span>}
        {(diag?.upstreamModel ?? data.refusal.upstreamModel) && (
          <span>上游模型 {diag?.upstreamModel ?? data.refusal.upstreamModel}</span>
        )}
        {data.refusal.upstreamStatus != null && <span>上游 HTTP {data.refusal.upstreamStatus}</span>}
      </div>
    </div>}
    {activeTab === 'diagnosis' && data.refusal && <div className="space-y-3">
      {diag?.upstreamText && <div className="space-y-1.5 rounded-md border bg-background p-3">
        <div className="flex items-center justify-between text-xs font-medium">
          <span>上游原始回复正文</span>
          {diag.upstreamTextTruncated && <span className="text-amber-600 dark:text-amber-400">超过 64 KiB 已截断</span>}
        </div>
        <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-5">{diag.upstreamText}</pre>
      </div>}
      {diag?.upstreamThinking && <div className="space-y-1.5 rounded-md border bg-background p-3">
        <div className="flex items-center justify-between text-xs font-medium">
          <span>上游思考内容（含被客户端隐藏的 thinking，共 {diag.upstreamThinking.length.toLocaleString()} 字）</span>
          {diag.upstreamThinkingTruncated && <span className="text-amber-600 dark:text-amber-400">超过 64 KiB 已截断</span>}
        </div>
        <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-5">{diag.upstreamThinking}</pre>
      </div>}
      {diag?.upstreamRawEvent != null && <div className="space-y-1.5 rounded-md border bg-background p-3">
        <div className="text-xs font-medium">上游原始拒答帧（metadataEvent / CreateResponse 诊断）</div>
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all font-mono text-xs leading-5">{JSON.stringify(diag.upstreamRawEvent, null, 2)}</pre>
      </div>}
      {diag?.fallbackRefusal && <div className="space-y-2 rounded-md border border-amber-500/30 bg-amber-500/5 p-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs">
          <span className="font-medium text-amber-700 dark:text-amber-300">回退模型再次拒答</span>
          {diag.fallbackRefusal.upstreamModel && <span>模型 {diag.fallbackRefusal.upstreamModel}</span>}
          {diag.fallbackRefusal.credentialId != null && <span>凭证 #{diag.fallbackRefusal.credentialId}</span>}
          {diag.fallbackRefusal.endpoint && <span>端点 {diag.fallbackRefusal.endpoint}</span>}
          {diag.fallbackRefusal.detail && <span className="text-muted-foreground">{diag.fallbackRefusal.detail}</span>}
        </div>
        {diag.fallbackRefusal.upstreamText && <pre className="max-h-40 overflow-auto whitespace-pre-wrap break-words rounded border bg-background p-2 font-mono text-xs leading-5">{diag.fallbackRefusal.upstreamText}</pre>}
        {diag.fallbackRefusal.upstreamThinking && <details className="rounded border bg-background p-2 text-xs">
          <summary className="cursor-pointer font-medium text-muted-foreground">展开回退模型思考内容（{diag.fallbackRefusal.upstreamThinking.length.toLocaleString()} 字）</summary>
          <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-5">{diag.fallbackRefusal.upstreamThinking}</pre>
        </details>}
        {diag.fallbackRefusal.upstreamRawEvent != null && <details className="rounded border bg-background p-2 text-xs">
          <summary className="cursor-pointer font-medium text-muted-foreground">展开回退模型原始拒答帧</summary>
          <pre className="mt-2 max-h-56 overflow-auto whitespace-pre-wrap break-all font-mono text-xs leading-5">{JSON.stringify(diag.fallbackRefusal.upstreamRawEvent, null, 2)}</pre>
        </details>}
      </div>}
      {!diag?.upstreamText && !diag?.upstreamThinking && diag?.upstreamRawEvent == null && !diag?.fallbackRefusal && (
        <p className="text-xs text-muted-foreground">该记录为旧版本采集或上游未返回额外诊断字段，可切换至「原始请求」「响应 / SSE」查看。</p>
      )}
      {conversation && <div className="space-y-2 rounded-md border bg-background p-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-medium">
          <span>对话末尾快捷视图（共 {conversation.totalTurns} 轮，展示最后 {conversation.recentTurns.length} 轮）</span>
          {conversation.systemChars > 0 && <span className="text-muted-foreground">System 提示词 {conversation.systemChars.toLocaleString()} 字符</span>}
        </div>
        {conversation.systemChars > 0 && <details className="rounded border bg-muted/20 p-2 text-xs">
          <summary className="cursor-pointer font-medium text-muted-foreground">展开 System 提示词摘要</summary>
          <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-5">{conversation.systemPreview}</pre>
        </details>}
        <div className="space-y-2">
          {conversation.recentTurns.map((turn) => (
            <div key={turn.index} className="rounded border bg-muted/10 p-2.5">
              <div className="mb-1 flex items-center gap-2 text-[11px] text-muted-foreground">
                <Badge variant={turn.role === 'user' ? 'default' : 'secondary'}>{turn.role}</Badge>
                <span>第 {turn.index} 轮</span>
              </div>
              <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words font-mono text-xs leading-5">{clipText(turn.text, 4000) || '（空内容）'}</pre>
            </div>
          ))}
        </div>
      </div>}
    </div>}
    {activeTab !== 'diagnosis' && <>
      {isRequest && redactedMediaCount > 0 && (
        <p className="text-xs text-muted-foreground">已将请求中的 {redactedMediaCount} 处内联 base64 图片/文件替换为长度与 SHA-256 摘要，完整保留全部文本上下文。</p>
      )}
      {truncated && <p className="text-xs text-amber-600 dark:text-amber-400">
        {data.refusal && isRequest
          ? '请求文本超过 4 MiB 上限，已保留首尾片段（含系统提示词开头与末尾触发轮次）；实际转发内容保持完整。'
          : '正文超过 256 KiB，仅保存前缀；实际转发内容保持完整。'}
      </p>}
      {isLargeFolded && <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-xs">
        <span>原文共 {formattedBody.length.toLocaleString()} 字符，页面预览已自动折叠中间部分以避免卡顿；复制/导出均为完整原文。</span>
        <Button size="sm" variant="outline" onClick={() => setShowFullBody(true)}>展开全部</Button>
      </div>}
      {!isRequest && data.state === 'running' && <p className="text-xs text-muted-foreground">请求仍在执行，响应正文结束或断开后保存。此处会自动刷新。</p>}
      <pre className="max-h-[32rem] overflow-auto whitespace-pre-wrap break-all rounded-md border bg-background p-4 font-mono text-xs leading-5">{renderedBody || '暂无正文'}</pre>
    </>}
  </div>
}

export function RequestObservationPage() {
  const client = useQueryClient()
  const [page, setPage] = useState(0)
  const [keyFilter, setKeyFilter] = useState('')
  const [onlyRefusal, setOnlyRefusal] = useState(false)
  const { data: keys } = useClientKeys()
  const config = useQuery({ queryKey: ['observation-config'], queryFn: getObservationConfig })
  const save = useMutation({
    mutationFn: setObservationConfig,
    onSuccess: (value) => { client.setQueryData(['observation-config'], value); toast.success('观察配置已保存') },
    onError: () => toast.error('保存失败，请重试'),
  })
  const list = useQuery({
    queryKey: ['observations', keyFilter, page, onlyRefusal],
    queryFn: () => getObservations(keyFilter ? Number(keyFilter) : undefined, page * 25, onlyRefusal),
    refetchInterval: 5000,
  })
  const update = (patch: Partial<ObservationConfig>) => {
    if (config.data) save.mutate({ ...config.data, ...patch })
  }
  const names = new Map((keys?.keys ?? []).map((key) => [key.id, key.name]))
  const columns: ConsoleColumn<ObservationSummary>[] = [
    { id: 'time', header: '时间', cell: (row) => <span className="whitespace-nowrap">{new Date(row.ts).toLocaleString('zh-CN', { hour12: false })}</span> },
    { id: 'key', header: '客户端 Key', cell: (row) => names.get(row.keyId) ?? `#${row.keyId}` },
    { id: 'model', header: '模型 / 接口', cell: (row) => <div><div>{row.model ?? '未解析模型'}</div><div className="mt-1 text-[11px] text-muted-foreground">{row.path}</div></div> },
    { id: 'features', header: '内容特征', cell: (row) => <Features labels={row.labels} /> },
    { id: 'status', header: '状态', cell: (row) => <div className="flex flex-wrap items-center gap-2">
      {row.refusal ? <Badge variant="warning">上游拒答</Badge> : STATES[row.state]}
      <span className="text-muted-foreground">{row.statusCode ?? '—'}</span>
    </div> },
    { id: 'duration', header: '耗时', align: 'right', cell: (row) => row.state === 'running' ? '—' : `${(row.durationMs / 1000).toFixed(2)}s` },
  ]
  const selectClass = 'h-9 max-w-full rounded-md border border-input bg-background px-3 text-sm'
  return <div className="console-scope space-y-4">
    <PageHeader breadcrumbs={[{ label: '控制台' }, { label: '请求日志' }, { label: '内容观察', active: true }]}
      icon={<ScanText className="h-4 w-4" />} title="内容观察"
      description="查看上游拒答和指定 Key 的请求与响应。" />
    <section className="space-y-3 rounded-lg border bg-card p-4" aria-label="内容观察设置">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <label htmlFor="auto-log-refusals" className="text-sm font-medium">自动记录拒答</label>
          <p className="mt-1 text-xs text-muted-foreground">开启后，所有客户端 Key 遇到上游内容过滤时会无损保存完整文本上下文、上游隐藏思考与原始拒答帧。</p>
        </div>
        <Switch id="auto-log-refusals" checked={config.data?.autoLogRefusals ?? false}
          disabled={!config.data || save.isPending} onCheckedChange={(autoLogRefusals) => update({ autoLogRefusals })} />
      </div>
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <label htmlFor="observation-key" className="text-sm font-medium">检测专用 Key</label>
          <p className="mt-1 text-xs text-muted-foreground">在检测网站填写同一把 Key，即可将本轮检测与普通调用区分。</p>
        </div>
        <div className="flex flex-wrap items-center gap-3">
          <select id="observation-key" className={selectClass} value={config.data?.keyId ?? ''}
            disabled={!config.data || save.isPending} onChange={(event) => update({ keyId: event.target.value ? Number(event.target.value) : null, enabled: false })}>
            <option value="">请选择客户端 Key</option>
            {keys?.keys.filter((key) => key.id > 0).map((key) => <option key={key.id} value={key.id}>{key.name}{key.disabled ? '（已停用）' : ''}</option>)}
          </select>
          <label className="flex items-center gap-2 text-sm">
            <Switch aria-label="开启内容观察" checked={config.data?.enabled ?? false}
              disabled={!config.data?.keyId || save.isPending} onCheckedChange={(enabled) => update({ enabled })} />
            {config.data?.enabled ? '观察中' : '已关闭'}
          </label>
        </div>
      </div>
      <p className="text-xs leading-5 text-muted-foreground">拒答记录永久保留且采用 gzip 压缩存储完整文本上下文（自动省略图片/文件 base64，单条文本上限 4 MiB 超限时保留首尾）并附带上游诊断详情，支持单条删除。普通观察记录保留 24 小时，最多 500 条（请求与响应各最多 256 KiB）。</p>
      {config.isError && <p className="text-sm text-destructive">配置读取失败。<Button variant="link" onClick={() => config.refetch()}>重试</Button></p>}
    </section>
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div className="flex flex-wrap items-center gap-3">
        <select aria-label="筛选观察记录的 Key" className={selectClass} value={keyFilter}
          onChange={(event) => { setKeyFilter(event.target.value); setPage(0) }}>
          <option value="">全部客户端 Key</option>
          {keys?.keys.map((key) => <option key={key.id} value={key.id}>{key.name}</option>)}
        </select>
        <label className="flex items-center gap-2 text-sm">
          <Switch checked={onlyRefusal} onCheckedChange={(checked) => { setOnlyRefusal(checked); setPage(0) }} />
          仅看拒答
        </label>
      </div>
      <div className="flex items-center gap-2 text-xs text-muted-foreground">
        <span>{list.data?.total ?? 0} 条 · 每 5 秒刷新</span>
        <Button size="sm" variant="outline" aria-label="刷新观察记录" onClick={() => list.refetch()} disabled={list.isFetching}>
          <RefreshCw className={`h-3.5 w-3.5 ${list.isFetching ? 'animate-spin' : ''}`} />
        </Button>
      </div>
    </div>
    {list.isError && <p className="text-sm text-destructive">记录读取失败，请刷新重试。</p>}
    <ConsoleTable rows={list.data?.records ?? []} columns={columns} rowKey={(row) => row.id}
      loading={list.isLoading} renderExpandedRow={(row) => <Detail id={row.id} hasRefusal={Boolean(row.refusal)} />}
      empty={onlyRefusal ? '暂无已捕获的拒答记录。' : '暂无内容观察记录。'} />
    {(list.data?.total ?? 0) > 25 && <div className="flex justify-center gap-3">
      <Button size="sm" variant="outline" disabled={page === 0} onClick={() => setPage(page - 1)}>上一页</Button>
      <span className="self-center text-sm">第 {page + 1} 页</span>
      <Button size="sm" variant="outline" disabled={(page + 1) * 25 >= (list.data?.total ?? 0)} onClick={() => setPage(page + 1)}>下一页</Button>
    </div>}
  </div>
}
