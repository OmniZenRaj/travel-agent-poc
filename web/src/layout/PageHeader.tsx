import {useQuery, useQueryClient} from '@tanstack/react-query';
import {Avatar} from '@workday/canvas-kit-react/avatar';
import {TertiaryButton} from '@workday/canvas-kit-react/button';
import {BodyText, Heading} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';
import {Link} from 'react-router';

import {useApi} from '../api/ApiProvider.tsx';
import {meQuery} from '../api/trips';
import {useSession} from '../auth/session.tsx';

const styles = {
  bar: createStyles({
    display: 'flex',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: cssVar(system.gap.md),
    padding: `${cssVar(system.padding.md)} ${cssVar(system.padding.xl)}`,
    borderBottom: `1px solid ${cssVar(system.color.border.divider)}`,
  }),
  title: createStyles({color: 'inherit', textDecoration: 'none'}),
  who: createStyles({
    display: 'flex',
    alignItems: 'center',
    gap: cssVar(system.gap.sm),
  }),
};

export function PageHeader() {
  const client = useApi();
  const queryClient = useQueryClient();
  const {signOut} = useSession();
  // Not suspending: the bar stays put while the name loads, and a failed /me does not take the page down.
  const {data: me} = useQuery(meQuery(client));

  return (
    <header className={styles.bar}>
      <Link to="/" className={styles.title}>
        <Heading size="small" as="p">
          Travel
        </Heading>
      </Link>
      <div className={styles.who}>
        {me && (
          <>
            <Avatar name={me.name} size="extraSmall" isDecorative />
            <BodyText size="medium">{me.name}</BodyText>
          </>
        )}
        <TertiaryButton
          onClick={() => {
            signOut();
            queryClient.clear();
          }}
        >
          Sign out
        </TertiaryButton>
      </div>
    </header>
  );
}
