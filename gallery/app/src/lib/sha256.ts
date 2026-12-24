/** The one SHA-256 of the gallery: the hex digest of the parts' bytes, in order. Strings are hashed as UTF-8. */
export async function sha256(parts: BlobPart[]): Promise<string> {
  const bytes = await crypto.subtle.digest('SHA-256', await new Blob(parts).arrayBuffer())
  return Array.from(new Uint8Array(bytes), b => b.toString(16).padStart(2, '0')).join('')
}
