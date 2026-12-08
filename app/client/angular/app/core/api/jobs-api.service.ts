// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';
import type { JobStatusResponse, JobSummaryResponse } from './api.models';

/** Plain HTTP access to managed jobs. Tracking lives in JobTrackerService. */
@Injectable({ providedIn: 'root' })
export class JobsApiService {
  private readonly http = inject(HttpClient);

  list(): Observable<JobSummaryResponse[]> {
    return this.http.get<JobSummaryResponse[]>('/api/jobs');
  }

  status(jobId: string): Observable<JobStatusResponse> {
    return this.http.get<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}`);
  }

  cancel(jobId: string): Observable<JobStatusResponse> {
    return this.http.post<JobStatusResponse>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {});
  }
}
