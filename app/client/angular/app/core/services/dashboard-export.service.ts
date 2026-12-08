// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { Injectable, inject } from '@angular/core';
import { tap } from 'rxjs';
import type { DashboardType } from '../api/api.models';
import { ExportApiService, type ExportDashboardRequest, type ExportDashboardResult } from '../api/export-api.service';
import { OperationsService } from './operations.service';

/** PDF exports keep running, and still download, after the user leaves the page. */
@Injectable({ providedIn: 'root' })
export class DashboardExportService {
  private readonly api = inject(ExportApiService);
  private readonly operations = inject(OperationsService);

  run(request: ExportDashboardRequest): void {
    const key = `export.${request.dashboardType}`;
    if (this.operations.pending(key)) return;
    this.operations.run(
      key,
      this.api.dashboardPdf(request).pipe(tap((result) => this.save(result))),
      'Failed to export dashboard.',
    );
  }

  pending(type: DashboardType): boolean {
    return this.operations.pending(`export.${type}`);
  }

  error(type: DashboardType): string | null {
    return this.operations.error(`export.${type}`);
  }

  private save(result: ExportDashboardResult): void {
    const url = URL.createObjectURL(result.blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = result.fileName;
    anchor.click();
    URL.revokeObjectURL(url);
  }
}
