import {Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

const styles = {
  page: createStyles({
    display: 'flex',
    justifyContent: 'center',
    padding: cssVar(system.padding.xl),
  }),
};

// Placeholder: Task 9 replaces this with the routed app.
export default function App() {
  return (
    <main className={styles.page}>
      <Heading size="large" as="h1">
        Travel
      </Heading>
    </main>
  );
}
