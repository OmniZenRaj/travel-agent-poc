import openapi from '../../openapi.json';
import type {components} from './schema';

// Aliases over the generated schema (schema.d.ts is built from openapi.json by `npm run gen:api`).
type Schemas = components['schemas'];

export type TripView = Schemas['TripView'];
export type TripRecord = Schemas['TripRecord'];
export type TripList = Schemas['TripList'];
export type ApprovalRecord = Schemas['ApprovalRecord'];
export type FlightOption = Schemas['FlightOption'];
export type FlightOptionLeg = Schemas['FlightOptionLeg'];
export type MonetaryAmount = Schemas['MonetaryAmount'];
export type ConversationTurn = Schemas['ConversationTurn'];
export type Viewer = Schemas['Viewer'];

// The limit has one source: the service's schema.
export const MAX_MESSAGE_CHARACTERS: number = openapi.components.schemas.MessageBody.properties.text.maxLength;
