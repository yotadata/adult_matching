// 取得の再試行。通信の失敗は間隔を空けて 2 回まで試し直し、429 と 5xx は相手を休ませるために止める。
export class HaltError extends Error {}

const sleepMs = (ms: number) => new Promise((r) => setTimeout(r, ms));

export async function withRetry<T>(request: () => Promise<T>, { delays = [5000, 20000], sleep = sleepMs } = {}): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    try {
      return await request();
    } catch (error: any) {
      const status = error?.response?.status;
      if (status === 429 || status >= 500) throw new HaltError(`HTTP ${status}`);
      if (status || attempt >= delays.length) throw error;
      await sleep(delays[attempt]);
    }
  }
}

// 作品の取得が続けて失敗するときは、遮断や通信断とみなして打ち切る
export function failureBreaker(limit = 3) {
  let count = 0;
  return (ok: boolean) => {
    count = ok ? 0 : count + 1;
    return count >= limit;
  };
}
