// 取得値が空の列は送らず、既存値を残す(空の定義は scripts/data_quality/video-upsert.ts と同じ)。
const isEmpty = (value) =>
  value === null || value === undefined || (typeof value === 'string' && value.trim() === '');

async function updateVideo(db, { external_id: externalId, ...columns }) {
  const values = Object.fromEntries(Object.entries(columns).filter(([, value]) => !isEmpty(value)));
  if (Object.keys(values).length === 0) return;
  const { error } = await db.from('videos').update(values).eq('external_id', externalId);
  if (error) throw new Error(error.message);
}

module.exports = { updateVideo };
