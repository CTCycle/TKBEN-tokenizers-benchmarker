// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, OnInit, computed, effect, inject, signal, untracked } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormControl, FormGroup, ReactiveFormsModule, Validators } from '@angular/forms';
import { SettingsApiService } from '../core/api/settings-api.service';
import { errorMessage } from '../core/api/error-utils';
import { OperationsService } from '../core/services/operations.service';
import type { PathSettings } from '../core/api/api.models';

const SAVE_OPERATION = 'paths.save';

@Component({
  selector: 'app-directory-settings',
  imports: [ReactiveFormsModule],
  templateUrl: './directory-settings.component.html',
})
export class DirectorySettingsComponent implements OnInit {
  private readonly api = inject(SettingsApiService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly operations = inject(OperationsService);
  private readonly loadError = signal<string | null>(null);

  protected readonly paths = signal<PathSettings | null>(null);
  protected readonly loading = signal(true);
  protected readonly saving = computed(() => this.operations.pending(SAVE_OPERATION));
  protected readonly error = computed(() => this.loadError() ?? this.operations.error(SAVE_OPERATION));

  protected readonly form = new FormGroup({
    dataDir: new FormControl('', { nonNullable: true, validators: [Validators.required] }),
    logDir: new FormControl('', { nonNullable: true, validators: [Validators.required] }),
  });

  constructor() {
    let seen = this.operations.completed(SAVE_OPERATION);
    effect(() => {
      const completed = this.operations.completed(SAVE_OPERATION);
      if (completed === seen) return;
      seen = completed;
      untracked(() => this.load());
    });
  }

  ngOnInit(): void {
    this.load();
  }

  private load(): void {
    this.api.getPaths().pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (paths) => {
        this.apply(paths);
        this.loading.set(false);
      },
      error: (error: unknown) => {
        this.loadError.set(errorMessage(error, 'Unable to load directory settings.'));
        this.loading.set(false);
      },
    });
  }

  protected save(): void {
    if (this.form.invalid || this.saving()) return;
    const { dataDir, logDir } = this.form.getRawValue();
    this.loadError.set(null);
    this.operations.run(
      SAVE_OPERATION,
      this.api.putPaths({ data_dir: dataDir.trim(), log_dir: logDir.trim() }),
      'Unable to save directory settings.',
    );
  }

  private apply(paths: PathSettings): void {
    this.paths.set(paths);
    this.form.reset({ dataDir: paths.data_dir, logDir: paths.log_dir });
  }
}
