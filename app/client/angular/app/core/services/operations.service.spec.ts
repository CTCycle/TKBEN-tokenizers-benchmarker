// Copyright © 2023 Thomas Virdis
// Licensed under the MIT License.

import { TestBed } from '@angular/core/testing';
import { Observable, Subject, defer } from 'rxjs';
import { describe, expect, it, vi } from 'vitest';
import { OperationsService } from './operations.service';

describe('OperationsService', () => {
  it('runs one request per key and keeps the outcome for later visits', () => {
    const operations = TestBed.inject(OperationsService);
    const response = new Subject<void>();
    const subscribed = vi.fn();
    const request$: Observable<void> = defer(() => { subscribed(); return response; });

    operations.run('keys.add', request$, 'Failed');
    operations.run('keys.add', request$, 'Failed');
    expect(subscribed).toHaveBeenCalledTimes(1);
    expect(operations.pending('keys.add')).toBe(true);

    response.next();
    expect(operations.pending('keys.add')).toBe(false);
    expect(operations.completed('keys.add')).toBe(1);
    expect(operations.completedWithin('keys')).toBe(1);
    expect(operations.completedWithin('key')).toBe(0);
  });

  it('tracks concurrent keys independently and surfaces failures until cleared', async () => {
    const operations = TestBed.inject(OperationsService);
    const first = new Subject<void>();
    const second = new Subject<void>();
    operations.run('keys.update:1', first, 'Failed to update key.');
    operations.run('keys.update:2', second, 'Failed to update key.');

    first.error({ error: { detail: 'Key is in use.' } });
    await vi.waitFor(() => expect(operations.error('keys.update:1')).toBe('Key is in use.'));
    expect(operations.pending('keys.update:2')).toBe(true);
    expect(operations.errorWithin('keys')).toBe('Key is in use.');

    operations.clearErrors('keys');
    expect(operations.errorWithin('keys')).toBeNull();
    expect(operations.pending('keys.update:2')).toBe(true);
  });
});
