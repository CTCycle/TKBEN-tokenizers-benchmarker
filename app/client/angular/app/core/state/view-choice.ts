// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

/**
 * Decides whether a finished job may replace what is on screen: only when the
 * user has not chosen something else since starting it.
 */
export class ViewChoice {
  private current = 0;
  private readonly marks = new Map<string, number>();

  /** Call when the user picks what to look at. */
  changed(): void {
    this.current += 1;
  }

  /** Capture when the user asks for work, before the job has an id. */
  mark(): number {
    return this.current;
  }

  remember(jobId: string, mark: number): void {
    this.marks.set(jobId, mark);
  }

  /** `undefined` for a job this page session did not start, e.g. one restored after a reload. */
  take(jobId: string): boolean | undefined {
    const mark = this.marks.get(jobId);
    this.marks.delete(jobId);
    return mark === undefined ? undefined : mark === this.current;
  }
}
