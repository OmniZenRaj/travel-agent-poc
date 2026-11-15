import {queryOptions, type QueryClient} from '@tanstack/react-query';
import type {Client} from 'openapi-fetch';

import {ApiError, unwrap} from './client';
import {freshness, POLL_WHILE_BUSY_MS} from './refreshPolicy';
import type {paths} from './schema';
import type {TripView} from './types';

type ApiClient = Client<paths>;

export const SEND_TIMEOUT_MS = 60_000;

export const tripKeys = {
  all: ['trips'],
  list: () => [...tripKeys.all, 'list'],
  detail: (id: string) => [...tripKeys.all, 'detail', id],
  me: ['me'],
} as const;

// Poll only while the agent works on the trip. An approver may take hours, so a trip waiting for
// one is not polled: the traveler checks for an answer (TripHeading).
export function tripPollInterval(view: TripView | undefined): number | false {
  return view?.busy ? POLL_WHILE_BUSY_MS : false;
}

export const tripQuery = (client: ApiClient, id: string) =>
  queryOptions({
    queryKey: tripKeys.detail(id),
    queryFn: async ({signal}) =>
      unwrap(await client.GET('/trips/{trip_id}', {params: {path: {trip_id: id}}, signal})),
    refetchInterval: (query) => tripPollInterval(query.state.data),
    ...freshness('tripDetail'),
  });

export const tripListQuery = (client: ApiClient) =>
  queryOptions({
    queryKey: tripKeys.list(),
    queryFn: async ({signal}) => unwrap(await client.GET('/trips', {signal})),
    ...freshness('tripList'),
  });

export const meQuery = (client: ApiClient) =>
  queryOptions({
    queryKey: tripKeys.me,
    queryFn: async ({signal}) => unwrap(await client.GET('/me', {signal})),
    ...freshness('me'),
  });

export async function openTrip(client: ApiClient): Promise<TripView> {
  return unwrap(await client.POST('/trips'));
}

export async function sendMessage(
  client: ApiClient,
  tripId: string,
  text: string,
  signal: AbortSignal,
): Promise<TripView> {
  return unwrap(
    await client.POST('/trips/{trip_id}/messages', {
      params: {path: {trip_id: tripId}},
      body: {text},
      signal,
    }),
  );
}

export async function requestApproval(
  client: ApiClient,
  tripId: string,
  pauseId: string,
  offerId: string | null,
): Promise<TripView> {
  return unwrap(
    await client.POST('/trips/{trip_id}/answers', {
      params: {path: {trip_id: tripId}},
      body: {pause_id: pauseId, answer: {offer_id: offerId}},
    }),
  );
}

export function applyView(queryClient: QueryClient, view: TripView): void {
  queryClient.setQueryData(tripKeys.detail(view.trip_id), view);
  void queryClient.invalidateQueries({queryKey: tripKeys.list()});
}

// The service's 409 texts (trip_service.py NotWaiting, api.py Busy). The record-conflict 409 is neither.
export function isMovedOn(error: unknown): boolean {
  return (
    error instanceof ApiError &&
    error.status === 409 &&
    error.detail !== null &&
    (error.detail.includes('not waiting for an answer') || error.detail.includes('no longer waiting'))
  );
}

export function isBusy(error: unknown): boolean {
  return error instanceof ApiError && error.status === 409 && error.detail !== null && error.detail.includes('busy');
}
