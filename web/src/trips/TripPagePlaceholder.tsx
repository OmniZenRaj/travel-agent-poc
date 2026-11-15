import {Heading} from '@workday/canvas-kit-react/text';
import {BodyText} from '@workday/canvas-kit-react/text';
import {useParams} from 'react-router';

// Placeholder: Task 10 replaces this with the trip screen.
export function TripPagePlaceholder() {
  const {tripId} = useParams();
  return (
    <>
      <Heading size="large" as="h1">
        Trip
      </Heading>
      <BodyText size="medium">{tripId}</BodyText>
    </>
  );
}
