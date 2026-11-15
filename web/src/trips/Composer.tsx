import {useRef, useState, type Ref} from 'react';
import {useFormStatus} from 'react-dom';
import {PrimaryButton, SecondaryButton} from '@workday/canvas-kit-react/button';
import {FormField} from '@workday/canvas-kit-react/form-field';
import {InformationHighlight} from '@workday/canvas-kit-react/information-highlight';
import {Modal, useModalModel} from '@workday/canvas-kit-react/modal';
import {TextArea} from '@workday/canvas-kit-react/text-area';
import {BodyText} from '@workday/canvas-kit-react/text';
import {createStyles, cssVar} from '@workday/canvas-kit-styling';
import {system} from '@workday/canvas-tokens-web';

import {MAX_MESSAGE_CHARACTERS, type TripView} from '../api/types';
import {messageText, type SendState} from './sendAction';
import type {TripStage} from './stage';

const styles = {
  form: createStyles({
    display: 'flex',
    flexDirection: 'column',
    gap: cssVar(system.gap.md),
  }),
  box: createStyles({width: '100%', boxSizing: 'border-box'}),
  send: createStyles({alignSelf: 'flex-end'}),
};

interface SendButtonProps {
  busy: boolean;
  // Set while an approval is pending: the click asks first instead of submitting.
  onAsk: (() => void) | null;
  buttonRef: Ref<HTMLButtonElement>;
}

function SendButton({busy, onAsk, buttonRef}: SendButtonProps) {
  const {pending} = useFormStatus();
  return (
    <PrimaryButton
      ref={buttonRef}
      type="submit"
      className={styles.send}
      disabled={busy || pending}
      onClick={
        onAsk
          ? (event) => {
              event.preventDefault();
              onAsk();
            }
          : undefined
      }
    >
      Send
    </PrimaryButton>
  );
}

interface ComposerProps {
  view: TripView;
  stage: TripStage;
  owner: boolean;
  state: SendState;
  formAction: (form: FormData) => void;
}

export function Composer({view, stage, owner, state, formAction}: ComposerProps) {
  const formRef = useRef<HTMLFormElement>(null);
  const sendRef = useRef<HTMLButtonElement>(null);
  const confirm = useModalModel({returnFocusRef: sendRef});

  // A 'working' notice goes away once the trip has moved on: the service was seen busy and is no
  // longer, or the agent has replied since the notice appeared.
  const agentTurns = view.messages.filter((turn) => turn.speaker === 'assistant').length;
  const [anchor, setAnchor] = useState({state, turns: agentTurns, sawBusy: view.busy});
  if (anchor.state !== state) setAnchor({state, turns: agentTurns, sawBusy: view.busy});
  else if (view.busy && !anchor.sawBusy) setAnchor({...anchor, sawBusy: true});
  const settled = (anchor.sawBusy && !view.busy) || agentTurns > anchor.turns;
  const notice = state.notice?.kind === 'working' && settled ? null : state.notice;

  if (!owner) {
    const name = view.names?.[view.owner_id] ?? view.owner_id;
    return <BodyText size="small">Only {name} can message about this trip</BodyText>;
  }

  const approvalPending = stage === 'approval_pending';
  // An empty message sends nothing, so there is nothing to confirm.
  const askFirst = () => {
    if (formRef.current && messageText(new FormData(formRef.current))) confirm.events.show();
  };

  return (
    <>
      {approvalPending && (
        <InformationHighlight variant="caution">
          <InformationHighlight.Icon />
          <InformationHighlight.Heading>Sending a message cancels the approval request</InformationHighlight.Heading>
        </InformationHighlight>
      )}
      <form ref={formRef} action={formAction} className={styles.form}>
        <FormField cs={styles.box} error={notice?.kind === 'error' ? 'error' : undefined}>
          <FormField.Label>Message to the travel agent</FormField.Label>
          <FormField.Input
            as={TextArea}
            cs={styles.box}
            name="text"
            rows={3}
            maxLength={MAX_MESSAGE_CHARACTERS}
            placeholder="Vancouver to Toronto, Nov 17 to 20, back by evening"
            defaultValue={state.draft}
            disabled={view.busy}
          />
          {notice?.kind === 'error' && <FormField.Hint role="alert">{notice.text}</FormField.Hint>}
          {notice?.kind === 'working' && <FormField.Hint>{notice.text}</FormField.Hint>}
        </FormField>
        <SendButton busy={view.busy} onAsk={approvalPending ? askFirst : null} buttonRef={sendRef} />
      </form>
      <Modal model={confirm}>
        <Modal.Overlay>
          <Modal.Card>
            <Modal.CloseIcon aria-label="Close" />
            <Modal.Heading>Cancel approval request and send?</Modal.Heading>
            <Modal.Body>
              <BodyText size="small">The approver will no longer be asked to respond to the current request.</BodyText>
              <Modal.ButtonGroup>
                <Modal.CloseButton as={PrimaryButton} onClick={() => formRef.current?.requestSubmit()}>
                  Cancel request and send
                </Modal.CloseButton>
                <Modal.CloseButton as={SecondaryButton}>Keep waiting</Modal.CloseButton>
              </Modal.ButtonGroup>
            </Modal.Body>
          </Modal.Card>
        </Modal.Overlay>
      </Modal>
    </>
  );
}
