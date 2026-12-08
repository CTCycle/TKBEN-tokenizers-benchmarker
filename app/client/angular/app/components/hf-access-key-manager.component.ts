// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, computed, effect, inject, signal, untracked } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormControl, ReactiveFormsModule, Validators } from '@angular/forms';
import { KeysApiService } from '../core/api/keys-api.service';
import { errorMessage } from '../core/api/error-utils';
import { OperationsService } from '../core/services/operations.service';
import type { HFAccessKeyListItem } from '../core/api/api.models';

@Component({
  selector: 'app-hf-access-key-manager',
  imports: [ReactiveFormsModule],
  templateUrl: './hf-access-key-manager.component.html',
})
export class HfAccessKeyManagerComponent {
  private readonly api = inject(KeysApiService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly operations = inject(OperationsService);
  private readonly localError = signal<string | null>(null);
  private readonly revealingId = signal<number | null>(null);
  protected readonly key = new FormControl('', { nonNullable: true, validators: [Validators.required] });
  protected readonly keys = signal<readonly HFAccessKeyListItem[]>([]);
  protected readonly revealed = signal<Record<number, string>>({});
  protected readonly loading = signal(true);
  protected readonly submitting = computed(() => this.operations.pending('keys.add'));
  protected readonly error = computed(() => this.localError() ?? this.operations.errorWithin('keys'));
  protected readonly encryptionReady = signal<boolean | null>(null);
  protected readonly initializing = computed(() => this.operations.pending('keys.initialize'));

  constructor() {
    this.loadEncryptionStatus();
    this.load();

    // Reload after any change, including one started on an earlier visit.
    let changes = this.operations.completedWithin('keys');
    let additions = this.operations.completed('keys.add');
    effect(() => {
      const changed = this.operations.completedWithin('keys');
      const added = this.operations.completed('keys.add');
      untracked(() => {
        if (added !== additions) this.key.reset();
        additions = added;
        if (changed === changes) return;
        changes = changed;
        this.loadEncryptionStatus();
        this.load();
      });
    });
  }

  protected isBusy(keyId: number): boolean {
    return this.revealingId() === keyId || this.operations.pending(`keys.update:${keyId}`);
  }

  private loadEncryptionStatus(): void {
    this.api.encryptionStatus().pipe(takeUntilDestroyed(this.destroyRef)).subscribe({ next: (status) => this.encryptionReady.set(status.initialized), error: (error: unknown) => { this.localError.set(errorMessage(error, 'Failed to read encryption status.')); this.encryptionReady.set(false); } });
  }

  protected initializeEncryption(): void {
    this.clearErrors();
    this.operations.run('keys.initialize', this.api.initializeEncryption(), 'Failed to generate encryption key.');
  }

  private load(): void {
    this.loading.set(true);
    this.api.list().pipe(takeUntilDestroyed(this.destroyRef)).subscribe({ next: (response) => { this.keys.set(response.keys); this.loading.set(false); }, error: (error: unknown) => { this.localError.set(errorMessage(error, 'Failed to load keys.')); this.loading.set(false); } });
  }

  protected addKey(): void {
    if (!this.encryptionReady()) return;
    if (this.key.invalid) {
      this.key.markAsTouched();
      return;
    }
    this.clearErrors();
    this.operations.run('keys.add', this.api.add(this.key.value), 'Failed to add key.');
  }

  protected toggleReveal(item: HFAccessKeyListItem): void {
    const existing = this.revealed()[item.id];
    if (existing) { const next = { ...this.revealed() }; delete next[item.id]; this.revealed.set(next); return; }
    this.clearErrors();
    this.revealingId.set(item.id);
    this.api.reveal(item.id).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({ next: (response) => { this.revealed.set({ ...this.revealed(), [item.id]: response.key_value }); this.revealingId.set(null); }, error: (error: unknown) => { this.localError.set(errorMessage(error, 'Failed to reveal key.')); this.revealingId.set(null); } });
  }

  protected toggleActivation(item: HFAccessKeyListItem): void {
    this.clearErrors();
    const request$ = item.is_active ? this.api.deactivate(item.id) : this.api.activate(item.id);
    this.operations.run(`keys.update:${item.id}`, request$, 'Failed to update key.');
  }

  protected deleteKey(item: HFAccessKeyListItem): void {
    if (!window.confirm(`Delete ${item.masked_preview}?`)) return;
    this.clearErrors();
    this.operations.run(`keys.update:${item.id}`, this.api.remove(item.id), 'Failed to delete key.');
  }

  private clearErrors(): void {
    this.localError.set(null);
    this.operations.clearErrors('keys');
  }
}
