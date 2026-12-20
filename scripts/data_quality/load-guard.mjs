// Serial ingestion only. Do not retry a throttled or unhealthy endpoint in the same batch.
export function makeGuardedFetch({minGapMs=400, timeoutMs=20000, fetchImpl=globalThis.fetch, now=Date.now, sleep=ms=>new Promise(r=>setTimeout(r,ms))}={}) {
  let lastStart=-Infinity, halted=false, inFlight=false;
  return async function guardedFetch(input, init={}) {
    if(halted || inFlight) throw new Error('Ingestion HTTP guard is closed');
    inFlight=true;
    try {
      await sleep(Math.max(0,lastStart+minGapMs-now()));
      lastStart=now();
      const timeout=AbortSignal.timeout(timeoutMs);
      const signal=init.signal ? AbortSignal.any([init.signal,timeout]) : timeout;
      const response=await fetchImpl(input,{...init,signal});
      if(response.status===429 || response.status>=500) {
        halted=true;
        throw new Error('Ingestion HTTP endpoint unavailable');
      }
      return response;
    } catch(error) {
      halted=true;
      throw error;
    } finally { inFlight=false; }
  };
}
