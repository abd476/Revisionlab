const $ = id => document.getElementById(id)
const draft = $('draft'), model = $('model'), run = $('run')
let response, busy = false

function refresh() {
  const words = draft.value.match(/\S+/g)?.length || 0
  $('count').textContent = words + (words === 1 ? ' word' : ' words') + ' · ' + draft.value.length + '/2000'
  $('example').hidden = !!draft.value
  $('clear').hidden = !draft.value
  run.disabled = busy || !words || !model.value
  run.textContent = busy ? 'Revising…' : 'Revise text  →'
  $('copy').disabled = !response
  $('copy').textContent = '⧉  Copy text'
  $('toggle').hidden = !response?.parts.some(p => p.status === 'suggestion')
  $('empty').hidden = !!response
  $('result').hidden = !response
  $('hint').textContent = busy ? 'Checking your draft locally…' : 'Your revision will appear here'
}

function reset() {
  response = null
  $('result').replaceChildren()
  $('status').textContent = ''
  refresh()
}

function render() {
  const result = $('result')
  result.replaceChildren()
  for (const part of response.parts) {
    const el = document.createElement(part.status === 'suggestion' && $('highlight').checked ? 'mark' : 'span')
    el.textContent = part.revision
    result.append(el)
  }
}

run.onclick = async () => {
  const text = draft.value, name = model.value
  busy = true
  reset()
  try {
    const res = await fetch('/v1/revisions', {
      method:'POST', headers:{'Content-Type':'application/json'},
      body:JSON.stringify({text,model:name})
    })
    const data = await res.json()
    if (text !== draft.value || name !== model.value) return
    if (!res.ok) throw Error(typeof data.detail === 'string' ? data.detail : 'Check your draft length.')
    response = data
    render()
    const n = data.parts.filter(p => p.status === 'suggestion').length
    const skipped = data.parts.filter(p => ['withheld','protected','too_long'].includes(p.status)).length
    $('status').textContent = (n ? n + (n === 1 ? ' edit' : ' edits') : 'No edits suggested') +
      (skipped ? ' · ' + skipped + ' kept for review' : '')
  } catch (err) {
    $('status').textContent = err instanceof TypeError ? 'Check the local server and retry.' : err.message
  } finally {
    busy = false
    refresh()
  }
}

draft.oninput = model.onchange = reset
$('highlight').onchange = render
$('example').onclick = () => {
  draft.value = 'The team made a decision to postpone the launch. Our engineers are currently in the process of testing the software.'
  reset()
}
$('clear').onclick = () => { draft.value = ''; reset(); draft.focus() }
$('help').onclick = () => $('info').showModal()
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(response.revision)
    $('copy').textContent = '✓ Copied'
  } catch { $('status').textContent = 'Select and copy the text manually.' }
}
draft.onkeydown = e => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') { e.preventDefault(); run.click() }
}

refresh()
fetch('/health').then(res => res.json()).then(data => {
  for (const name of data.models) model.add(new Option(name,name))
  if (data.models.includes('Replay')) model.value = 'Replay'
  model.disabled = false
  $('health').textContent = 'Local model online'
  $('health').className = 'ready'
  refresh()
}).catch(() => { $('health').textContent = $('hint').textContent = 'Local server unavailable. Reload to retry.' })
