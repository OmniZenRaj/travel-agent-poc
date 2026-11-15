import {useMutation, useQueryClient, useSuspenseQuery} from '@tanstack/react-query';
import {PrimaryButton} from '@workday/canvas-kit-react/button';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {Table} from '@workday/canvas-kit-react/table';
import {BodyText, Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';
import {Link, useNavigate} from 'react-router';

import {useApi} from '../api/ApiProvider.tsx';
import {applyView, openTrip, tripListQuery} from '../api/trips';
import type {TripList, TripRecord} from '../api/types';
import {useSession} from '../auth/session.tsx';
import {formatDay} from '../format';

const styles = {
  top: createStyles({
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: cssVar(system.gap.md),
  }),
  empty: createStyles({
    display: 'flex',
    flexDirection: 'column',
    alignItems: 'flex-start',
    gap: cssVar(system.gap.md),
  }),
};

// Display only: the service decides who sees a trip. A trip I do not own is one I approve.
function roleLabel(trip: TripRecord, workerId: string, list: TripList): string {
  if (trip.owner_id === workerId) return 'Your trip';
  const waiting = list.waiting_for_my_approval.some((a) => a.snapshot.trip_id === trip.trip_id);
  return waiting ? 'You approve: waiting on you' : 'You approve';
}

export function TripListPage() {
  const client = useApi();
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const {session} = useSession();
  const {data: list} = useSuspenseQuery(tripListQuery(client));
  const start = useMutation({
    mutationFn: () => openTrip(client),
    onSuccess: (view) => {
      applyView(queryClient, view);
      void navigate(`/trips/${view.trip_id}`);
    },
  });

  const startButton = (
    <PrimaryButton onClick={() => start.mutate()} disabled={start.isPending}>
      Start a trip
    </PrimaryButton>
  );
  const workerId = session?.workerId ?? '';

  return (
    <>
      <div className={styles.top}>
        <Heading size="large" as="h1">
          My trips
        </Heading>
        {list.trips.length > 0 && startButton}
      </div>
      {start.isError && (
        <InformationHighlight variant="critical" role="alert">
          <InformationHighlight.Icon />
          <InformationHighlight.Heading>The trip could not be started. Try again.</InformationHighlight.Heading>
        </InformationHighlight>
      )}
      {list.trips.length === 0 ? (
        <div className={styles.empty}>
          <BodyText size="medium">No trips yet</BodyText>
          {startButton}
        </div>
      ) : (
        <Table>
          <Table.Caption>My trips</Table.Caption>
          <Table.Head>
            <Table.Row>
              <Table.Header>Trip</Table.Header>
              <Table.Header>Opened</Table.Header>
              <Table.Header>Your role</Table.Header>
            </Table.Row>
          </Table.Head>
          <Table.Body>
            {list.trips.map((trip) => (
              <Table.Row key={trip.trip_id}>
                <Table.Cell>
                  <Link to={`/trips/${trip.trip_id}`}>Trip, opened {formatDay(trip.created_at)}</Link>
                </Table.Cell>
                <Table.Cell>{formatDay(trip.created_at)}</Table.Cell>
                <Table.Cell>{roleLabel(trip, workerId, list)}</Table.Cell>
              </Table.Row>
            ))}
          </Table.Body>
        </Table>
      )}
    </>
  );
}
