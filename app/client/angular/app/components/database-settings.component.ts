// Copyright © 2026 Thomas Virdis
// Licensed under the MIT License.

import { Component, DestroyRef, OnInit, computed, inject, signal } from '@angular/core';
import { takeUntilDestroyed } from '@angular/core/rxjs-interop';
import { FormControl, FormGroup, ReactiveFormsModule, Validators } from '@angular/forms';
import { tap } from 'rxjs';
import { SettingsApiService } from '../core/api/settings-api.service';
import { OperationsService } from '../core/services/operations.service';
import type {
  DatabaseBackend,
  DatabaseConfiguration,
  DatabaseConfigurationRequest,
} from '../core/api/api.models';

const SWITCH_OPERATION = 'database.switch';

@Component({
  selector: 'app-database-settings',
  imports: [ReactiveFormsModule],
  templateUrl: './database-settings.component.html',
})
export class DatabaseSettingsComponent implements OnInit {
  private readonly api = inject(SettingsApiService);
  private readonly destroyRef = inject(DestroyRef);
  private readonly operations = inject(OperationsService);
  private readonly localError = signal<string | null>(null);

  protected readonly configuration = signal<DatabaseConfiguration | null>(null);
  protected readonly loading = signal(true);
  protected readonly testing = signal(false);
  // The switch outlives this component; stays locked until the application reloads.
  protected readonly switching = computed(() => this.operations.pending(SWITCH_OPERATION) || this.operations.completed(SWITCH_OPERATION) > 0);
  protected readonly error = computed(() => this.localError() ?? this.operations.error(SWITCH_OPERATION));
  protected readonly notice = computed(() => this.operations.completed(SWITCH_OPERATION) > 0 ? 'Database switched. Reloading application data…' : null);
  protected readonly testResult = signal<{ success: boolean; message: string } | null>(null);
  private validatedCandidate: string | null = null;

  protected readonly form = new FormGroup({
    backend: new FormControl<DatabaseBackend>('sqlite', { nonNullable: true }),
    sqlitePath: new FormControl('database.db', { nonNullable: true, validators: [Validators.required] }),
    host: new FormControl('', { nonNullable: true }),
    port: new FormControl(5432, { nonNullable: true }),
    databaseName: new FormControl('', { nonNullable: true }),
    username: new FormControl('', { nonNullable: true }),
    password: new FormControl('', { nonNullable: true }),
    clearPassword: new FormControl(false, { nonNullable: true }),
    ssl: new FormControl(false, { nonNullable: true }),
    sslCa: new FormControl('', { nonNullable: true }),
    connectTimeout: new FormControl(30, { nonNullable: true, validators: [Validators.required, Validators.min(1)] }),
    insertBatchSize: new FormControl(1000, { nonNullable: true, validators: [Validators.required, Validators.min(1)] }),
  });

  ngOnInit(): void {
    this.form.valueChanges.pipe(takeUntilDestroyed(this.destroyRef)).subscribe(() => {
      this.validatedCandidate = null;
      this.testResult.set(null);
      this.localError.set(null);
      // Only a user edit dismisses a switch failure, not hydrating the form.
      if (this.form.dirty) this.operations.clearErrors(SWITCH_OPERATION);
    });
    this.api.getDatabase().pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (configuration) => {
        this.configuration.set(configuration);
        this.patchForm(configuration);
        this.loading.set(false);
        if (configuration.connection_status === 'unavailable') {
          this.localError.set(configuration.message ?? 'The active database is unavailable.');
        }
      },
      error: (response: { error?: { detail?: string } }) => {
        this.localError.set(response.error?.detail ?? 'Unable to load database settings.');
        this.loading.set(false);
      },
    });
  }

  protected backendChanged(): void {
    const postgres = this.form.controls.backend.value === 'postgresql';
    const pgControls = [
      this.form.controls.host,
      this.form.controls.databaseName,
      this.form.controls.username,
    ];
    for (const control of pgControls) {
      control.setValidators(postgres ? [Validators.required] : null);
      control.updateValueAndValidity();
    }
    this.form.controls.sqlitePath.setValidators(postgres ? null : [Validators.required]);
    this.form.controls.sqlitePath.updateValueAndValidity();
    this.testResult.set(null);
    this.localError.set(null);
  }

  protected testConnection(): void {
    if (this.form.invalid || this.testing() || this.switching()) {
      this.form.markAllAsTouched();
      return;
    }
    this.testing.set(true);
    this.testResult.set(null);
    this.validatedCandidate = null;
    this.localError.set(null);
    const request = this.toRequest();
    this.api.testDatabase(request).pipe(takeUntilDestroyed(this.destroyRef)).subscribe({
      next: (result) => {
        this.testResult.set({ success: result.success, message: result.message });
        this.validatedCandidate = result.success ? JSON.stringify(request) : null;
        this.testing.set(false);
      },
      error: (response: { error?: { detail?: string } }) => {
        this.localError.set(response.error?.detail ?? 'Unable to test this database connection.');
        this.testing.set(false);
      },
    });
  }

  protected switchDatabase(): void {
    if (this.form.invalid || this.testing() || this.switching() || !this.hasSuccessfulTest()) {
      this.form.markAllAsTouched();
      return;
    }
    this.localError.set(null);
    this.operations.run(
      SWITCH_OPERATION,
      this.api.switchDatabase(this.toRequest()).pipe(
        tap(() => window.setTimeout(() => window.location.reload(), 500)),
      ),
      'The database could not be activated.',
    );
  }

  protected hasSuccessfulTest(): boolean {
    return Boolean(
      this.testResult()?.success
      && this.validatedCandidate
      && !this.form.invalid
      && this.validatedCandidate === JSON.stringify(this.toRequest()),
    );
  }

  protected currentLabel(): string {
    const current = this.configuration();
    if (!current) return 'Checking';
    if (current.connection_status === 'unavailable') return 'Unavailable';
    return current.backend === 'sqlite' ? 'SQLite · Connected' : 'PostgreSQL · Connected';
  }

  private patchForm(configuration: DatabaseConfiguration): void {
    this.form.patchValue({
      backend: configuration.backend,
      sqlitePath: configuration.sqlite_path ?? 'database.db',
      host: configuration.host ?? '',
      port: configuration.port ?? 5432,
      databaseName: configuration.database_name ?? '',
      username: configuration.username ?? '',
      password: '',
      clearPassword: false,
      ssl: configuration.ssl,
      sslCa: configuration.ssl_ca ?? '',
      connectTimeout: configuration.connect_timeout,
      insertBatchSize: configuration.insert_batch_size,
    });
    this.form.markAsPristine();
    this.backendChanged();
  }

  private toRequest(): DatabaseConfigurationRequest {
    const value = this.form.getRawValue();
    const common = {
      backend: value.backend,
      connect_timeout: value.connectTimeout,
      insert_batch_size: value.insertBatchSize,
    };
    if (value.backend === 'sqlite') {
      return { ...common, sqlite_path: value.sqlitePath.trim() };
    }
    const request: DatabaseConfigurationRequest = {
      ...common,
      host: value.host.trim(),
      port: value.port,
      database_name: value.databaseName.trim(),
      username: value.username.trim(),
      ssl: value.ssl,
      ssl_ca: value.sslCa.trim(),
      clear_password: value.clearPassword,
    };
    if (value.password) request.password = value.password;
    return request;
  }
}
