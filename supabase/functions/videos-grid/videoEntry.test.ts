import { fillMissingSource, toVideoEntry } from './videoEntry.ts'

function assertEquals(actual: unknown, expected: unknown) {
  if (actual !== expected) throw new Error(`expected ${expected}, got ${actual}`)
}

Deno.test('どの枠でも RPC の source を video_source にする', () => {
  for (const slot of ['exploitation', 'exploitation_tag', 'popularity', 'exploration'] as const) {
    const entry = toVideoEntry({ id: 'a', source: 'mgs' }, slot)
    assertEquals(entry.video_source, 'mgs')
    assertEquals(entry.source, slot)
  }
})

Deno.test('source が欠けた行だけ DB の値で補う', async () => {
  const entries = [toVideoEntry({ id: 'a' }, 'popularity'), toVideoEntry({ id: 'b', source: 'FANZA' }, 'popularity')]
  let requested = ''
  await fillMissingSource(entries, (ids) => {
    requested = ids.join(',')
    return Promise.resolve([{ id: 'a', source: 'mgs' }])
  })
  assertEquals(requested, 'a')
  assertEquals(entries[0].video_source, 'mgs')
  assertEquals(entries[1].video_source, 'FANZA')
})
