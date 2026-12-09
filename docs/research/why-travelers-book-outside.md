# Why business travelers book outside the company tool

Research notes, 2026-12-09. Feeds the requirements for adoption: an agent nobody uses enforces no policy.

## Short version

- Most travelers do use the company tool (BCD: 90%), but 20% say they often have to go outside it.
- The top reasons are **content and price**: options missing, limited choice, cheaper elsewhere.
- Next come **changes, complex trips and policy exceptions**: the hard cases, not the easy ones.
- **Loyalty points** come up in every source, though they rank lower in BCD's numbers (13%).
- **Bleisure** (adding leisure days to a work trip): no source we found ranks it as a top reason for booking elsewhere. Navan names privacy as one ("employees may not want their employers to know that they're adding a leisure extension"). The source that called it the main reason was not found again.
- Travelers want AI to **recommend, not book**: 57% "AI recommends, I choose", 7% "AI books for me".

## Main source: BCD Travel, Traveler Insights: Online Booking Tools (April 2026)

833 business travelers worldwide. Vendor research (BCD sells Tripsource). Multi-select questions, so % add to more than 100.

- Page: https://www.bcdtravel.com/resources/traveler-insights-online-booking-tools/
- PDF: https://www.bcdtravel.com/wp-content/uploads/BCD-report_Traveler-insights_Online-booking-tools.pdf
- Companion survey of travel managers: https://www.bcdtravel.com/resources/travel-buyer-insights-online-booking-tools/

**Shortcomings of the tool**

| Reason | % |
|---|---|
| Poor search results (missing options, confusing filters) | 34 |
| Limited choice or availability | 31 |
| Worse price than other channels | 31 |
| Difficult to compare options | 26 |
| Complex changes or cancellations | 23 |
| Too many steps | 21 |
| Hard to find acceptable in-policy options | 21 |
| Poor mobile experience | 14 |
| Missing loyalty benefits | 13 |
| Checkout or payment issues | 6 |
| Issues with approval | 5 |

**When they go around it**

| Situation | % |
|---|---|
| Never go around it | 34 |
| Changes or disruptions | 23 |
| Complex or multi-segment trips | 19 |
| Last-minute bookings | 14 |
| Policy exceptions | 13 |
| Hotel-only trips | 11 |
| Day trips | 9 |
| Booking for several travelers | 8 |

**Where they book instead:** directly with the airline or hotel 29%, travel agent 23%, consumer sites 13%, an assistant or colleague 9%. 38% use only the company tool.

**What they value in the tool:** shows compliant, approved options 65%, all bookings in one place 62%, linked to expense reports 55%.

## Other sources

| Source | Finding |
|---|---|
| [Trip.Biz, The Invisible Spend in Business Travel (2026), via Open Jaw](https://openjaw.com/newsroom/other-news/2026/06/17/booking-leakage-69-of-biz-travellers-book-outside-corp-platform/) | 69% of travel managers say employees find flights and hotels on consumer sites that the company tool lacks. Companies with 20%+ of spend booked outside the platform blame missing content (53%). |
| [Navan, bleisure statistics (2026)](https://navan.com/blog/bleisure-travel-statistics) | 80% of business travelers book outside the company tool at least sometimes (Navan + Skift). 68% extend at least one trip a year (GBTA). Reasons given: rewards, privacy about leisure days. |
| [Spotnana, Why travelers book out of policy (2022)](https://www.spotnana.com/blog/why-travelers-book-out-of-policy-and-off-platform/) | Top three: loyalty benefits, missing fare options, cheaper fares on consumer sites. 2 in 5 US travelers book out of policy (BTN). |
| [The Business Travel Magazine, The trouble with bleisure (2025)](https://thebusinesstravelmag.com/the-trouble-with-bleisure/) | 75% of European travelers are interested in bleisure (FREENOW). Main concern is duty of care during the leisure days. |

All four are vendor or trade press; no independent study found.

## What it means for this design

| Finding | Where it lands |
|---|---|
| Content and price | Vendor adapter: more than one source; show why an offer is the best in-policy choice. |
| Changes and disruptions | Servicing node (change, cancel, undo) is not built yet. |
| Complex trips, several travelers | Plan-then-WOC; arranger rows in `docs/PARKING_LOT.md`. |
| Policy exceptions | Exception approval (cabin row in `docs/PARKING_LOT.md`). |
| Loyalty | Carry loyalty numbers in the traveler profile; prefer the traveler's programs when in policy. |
| Bleisure | Not modelled. Needs: split business vs personal cost, personal dates outside duty of care. Parking lot candidate. |
| AI recommends, human decides | Matches the human-approves-before-booking rule. |
