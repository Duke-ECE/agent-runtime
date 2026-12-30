export interface LlmEnvConfig {
  apiKey?: string;
  baseUrl: string;
  model: string;
}

export interface ServiceConfig {
  port: number;
  maxSessions: number;
  sessionTtlMinutes: number;
  llm: LlmEnvConfig;
  /** session-manager gRPC address; when unset, turn write-through is disabled. */
  sessionManagerAddr?: string;
  /** Shared service token sent as x-service-token metadata to session-manager. */
  serviceToken?: string;
  /** Max transcript messages fetched when hydrating a session on resume. */
  hydrationMaxTurns: number;
  /** Private gateway URL of the uncached title-provider lookup. */
  titleProviderUrl?: string;
  /** Dedicated token for the title-provider lookup. */
  titleProviderServiceToken?: string;
  /** Internal sandbox-manager gRPC address; unset keeps tools disabled. */
  sandboxManagerAddr?: string;
  /** Optional sandbox-only bearer token; never falls back to SERVICE_TOKEN. */
  sandboxServiceToken?: string;
  sandboxLifecycle?: boolean;
}

export function loadConfig(env: NodeJS.ProcessEnv = process.env): ServiceConfig {
  return {
    port: Number(env.PORT ?? 50052),
    maxSessions: Number(env.MAX_SESSIONS ?? 20),
    sessionTtlMinutes: Number(env.SESSION_TTL_MINUTES ?? 30),
    llm: {
      apiKey: env.LLM_API_KEY || undefined,
      baseUrl: env.LLM_BASE_URL || "https://api.openai.com/v1",
      model: env.LLM_MODEL || "gpt-4o-mini",
    },
    sessionManagerAddr: env.SESSION_MANAGER_ADDR || undefined,
    serviceToken: env.SERVICE_TOKEN || undefined,
    hydrationMaxTurns: Number(env.HYDRATION_MAX_TURNS ?? 50),
    titleProviderUrl: env.TITLE_PROVIDER_URL || undefined,
    titleProviderServiceToken: env.TITLE_PROVIDER_SERVICE_TOKEN || undefined,
    sandboxManagerAddr: env.SANDBOX_MANAGER_ADDR || undefined,
    sandboxServiceToken: env.SANDBOX_SERVICE_TOKEN || undefined,
    sandboxLifecycle: env.SANDBOX_WORKSPACE_LIFECYCLE === "1",
  };
}
