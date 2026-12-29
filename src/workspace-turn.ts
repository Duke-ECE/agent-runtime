interface WorkspaceTurnOperations {
  begin(): Promise<number>;
  renew(): Promise<void>;
  end(): Promise<void>;
}

export async function withWorkspaceTurn<T>(
  operations: WorkspaceTurnOperations,
  run: () => Promise<T>,
  leaseLost: () => void,
): Promise<T> {
  const heartbeatSeconds = await operations.begin();
  let renewal: Promise<void> | undefined;
  let lost = false;
  const heartbeat = setInterval(() => {
    if (renewal || lost) return;
    renewal = operations.renew().catch(() => {
      lost = true;
      leaseLost();
    }).finally(() => { renewal = undefined; });
  }, heartbeatSeconds * 1000);
  heartbeat.unref();
  try {
    const result = await run();
    if (lost) throw new Error("sandbox task lease was lost");
    return result;
  } finally {
    clearInterval(heartbeat);
    await renewal;
    await operations.end();
  }
}
