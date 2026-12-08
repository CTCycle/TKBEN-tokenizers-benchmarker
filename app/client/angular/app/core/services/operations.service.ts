// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { DestroyRef, Injectable, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { Observable } from 'rxjs';
import { errorMessageAsync } from '../api/error-utils';

interface OperationState {
  readonly pending: boolean;
  readonly error: string | null;
  readonly completed: number;
}

const IDLE: OperationState = { pending: false, error: null, completed: 0 };

/**
 * Runs one-shot requests that change something and are not managed jobs. The
 * request and its state are application-scoped, so leaving a page neither aborts
 * it nor loses its outcome. Keys group by dotted prefix, for example `keys.add`.
 */
@Injectable({ providedIn: 'root' })
export class OperationsService {
  private readonly destroyRef = inject(DestroyRef);
  private readonly states = signal<Readonly<Record<string, OperationState>>>({});

  /** Side effects that must happen even with no page listening belong in `request$`. */
  run(key: string, request$: Observable<unknown>, failure: string): void {
    if (this.pending(key)) return;
    this.patch(key, { pending: true, error: null });
    request$.pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: () => this.patch(key, { pending: false, completed: this.completed(key) + 1 }),
      error: (error: unknown) => {
        void errorMessageAsync(error, failure).then((message) => this.patch(key, { pending: false, error: message }));
      },
    });
  }

  pending(key: string): boolean {
    return this.state(key).pending;
  }

  error(key: string): string | null {
    return this.state(key).error;
  }

  completed(key: string): number {
    return this.state(key).completed;
  }

  completedWithin(prefix: string): number {
    return this.within(prefix).reduce((total, [, state]) => total + state.completed, 0);
  }

  errorWithin(prefix: string): string | null {
    return this.within(prefix).map(([, state]) => state.error).find((error) => error !== null) ?? null;
  }

  clearErrors(prefix: string): void {
    for (const [key, state] of this.within(prefix)) {
      if (state.error !== null) this.patch(key, { error: null });
    }
  }

  private state(key: string): OperationState {
    return this.states()[key] ?? IDLE;
  }

  private within(prefix: string): [string, OperationState][] {
    return Object.entries(this.states()).filter(([key]) => key === prefix || key.startsWith(`${prefix}.`));
  }

  private patch(key: string, changes: Partial<OperationState>): void {
    this.states.update((states) => ({ ...states, [key]: { ...(states[key] ?? IDLE), ...changes } }));
  }
}
