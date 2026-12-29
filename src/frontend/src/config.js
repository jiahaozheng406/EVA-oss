export const kBackendUrl = (
  import.meta.env.VITE_EVA_BACKEND_URL ?? ''
).replace(/\/$/, '');

export const kStaticDemo =
  !kBackendUrl && globalThis.location?.hostname?.endsWith('.github.io') === true;
