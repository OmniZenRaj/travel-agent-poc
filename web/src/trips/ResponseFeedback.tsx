import {useState} from 'react';
import {TertiaryButton} from '@workday/canvas-kit-react/button';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {thumbsDownIcon, thumbsUpIcon} from '@workday/canvas-system-icons-web';
import {system} from '@workday/canvas-tokens-web';

const styles = {
  row: createStyles({display: 'flex', gap: cssVar(system.gap.xs)}),
};

type Choice = 'good' | 'bad';

// SHORTCUT: the choice lives in this component and nothing is sent; the real fix is a feedback
// endpoint that records it against the run in LangSmith (parked).
export function ResponseFeedback() {
  const [choice, setChoice] = useState<Choice | null>(null);
  const toggle = (next: Choice) => setChoice((current) => (current === next ? null : next));

  return (
    <div className={styles.row}>
      <TertiaryButton
        size="small"
        icon={thumbsUpIcon}
        aria-label="Good response"
        aria-pressed={choice === 'good'}
        onClick={() => toggle('good')}
      />
      <TertiaryButton
        size="small"
        icon={thumbsDownIcon}
        aria-label="Bad response"
        aria-pressed={choice === 'bad'}
        onClick={() => toggle('bad')}
      />
    </div>
  );
}
