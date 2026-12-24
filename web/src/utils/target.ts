/** Text made only of what positions are written with: never sent to a name service. */
export function looksLikeCoordinates(text: string): boolean {
  return /^[\d\s+\-−–.,:;/hmsdº°'"′″]+$/i.test(text.trim());
}
