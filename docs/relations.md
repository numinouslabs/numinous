# What each relation means

The acts in the questions and the markets are written as `head → relation → tail`. This page says what each relation counts, so that you know what has to be reported for a statement to be correct or a market to end. The graph is built with these same definitions.

- **It has to be done.** A plan, an offer or a threat to do it does not count, except when the relation is itself one, such as `PROPOSES` or `THREATENS`.
- **A broad relation covers the narrower ones under it.** `AGREES_WITH` also counts when the act is reported as `AGREES_CEASEFIRE`. A narrower one covers only itself.
- **The place has to match** when there is one: near it does not count.
- **Direction matters** unless the relation is symmetric. See [Relation types](./miner-setup.md#relation-types).

`numi schema` lists the same relations. Company relations are in the [miner guide](./miner-setup.md#relation-types).

## AGREES_WITH

A formal agreement, truce or ceasefire with the other party, signed or explicitly announced. Mere talks are not an agreement.

| Narrower relation | What it means |
|---|---|
| `ACCEPTS` | A proposal, terms or invitation is accepted. |
| `RECOGNISES` | A state or government is recognised. |
| `ESTABLISHES_RELATIONS` | Diplomatic relations are opened, restored or normalised, an embassy reopened. |
| `SIGNS_AGREEMENT` | A treaty, agreement or memorandum is signed. |
| `AGREES_IN_PRINCIPLE` | A framework or tentative deal is announced but not signed. |
| `AGREES_CEASEFIRE` | A ceasefire or truce is agreed, announced or takes effect. |
| `EXTENDS_CEASEFIRE` | A ceasefire or truce is extended. |
| `SIGNS_PEACE_DEAL` | A peace agreement or final settlement is signed. |
| `EXCHANGES_PRISONERS` | Prisoners, hostages or bodies are exchanged. |
| `RATIFIES` | A parliament or state ratifies a treaty or agreement. |
| `JOINS` | A state accedes to an organisation, alliance or treaty. |
| `SIGNS_TRADE_DEAL` | A trade, energy or investment agreement between states. |
| `SIGNS_DEFENCE_PACT` | A defence pact, security guarantee or basing agreement. |

## ATTACKS

A physical attack, strike, armed clash, seizure of territory or killing that was carried out or explicitly claimed. Shooting down incoming missiles, drones or unidentified objects is defence, not an attack. A report of who holds an area, with no fighting or capture, is not an act.

| Narrower relation | What it means |
|---|---|
| `AIR_STRIKES` | Aircraft or helicopters bomb or fire missiles at a target; an air raid. |
| `MISSILE_STRIKES` | Ballistic, cruise or other surface-to-surface missiles are fired at a target. |
| `DRONE_STRIKES` | Long-range one-way attack drones (Shahed, Geran and similar) or armed drones are sent at a target. |
| `SHELLS` | Artillery, mortar, tank or rocket-artillery (MLRS, Grad) fire on a target. |
| `FIRES_ROCKETS` | Unguided rockets fired at a target by an armed group. |
| `FPV_STRIKES` | Small FPV or short-range loitering drones, or anti-tank guided missiles, hit a target. |
| `GLIDE_BOMBS` | Guided aerial bombs (KAB, FAB with glide kit) dropped on a target. |
| `BOMBS` | Planted bomb, IED, car bomb or suicide bombing. |
| `SHOOTS` | Small-arms fire, sniper fire or a shooting attack. |
| `CLASHES_WITH` | Armed clash or firefight between two forces. |
| `ASSASSINATES` | Targeted killing of a named person or commander. |
| `KILLS` | People are reported killed by a named actor and the means is not stated; a massacre. |
| `SHOOTS_DOWN` | A named or manned aircraft, helicopter or large drone is shot down. |
| `ATTACKS_VESSEL` | A ship at sea or in port is hit or attacked by missile, drone, boat, mine or boarding party fire. |
| `NAVAL_FIRES` | Naval gunfire or ship-launched strike on a land target. |
| `SABOTAGES` | Sabotage of a pipeline, cable, railway, power line, depot or factory, including arson. |
| `LAYS_MINES` | Mines laid at sea or on land. |
| `RAIDS` | A ground or special-forces raid into a place followed by withdrawal. |
| `USES_WMD` | Chemical, biological or radiological weapon used. |
| `EXPLOSION_AT` | Explosions or blasts are reported at a place and neither actor nor cause is stated. |
| `CAPTURES` | Ground forces take a named place, base, road or position. |
| `RECAPTURES` | Ground forces retake a named place they had lost. |
| `ENTERS` | Ground forces move into a named place they do not hold; an incursion or landing. |
| `INFILTRATES` | Small groups slip into a place held by the other side. |
| `REPELS` | A force repels an assault or advance on a named place. |
| `INVADES` | A state launches a ground invasion or major ground offensive across a border. |
| `DISPLACES` | People are reported displaced by a named actor or by fighting. |

## BLOCKADES

A blockade or a restriction on movement, access or passage is imposed, including the closure of a waterway.

| Narrower relation | What it means |
|---|---|
| `BESIEGES` | Encircle a named place or cut the roads into it. |
| `CLOSES_ROUTE` | A strait, canal, border crossing or road is closed or declared closed. |
| `CLOSES_AIRSPACE` | A state closes all or part of its airspace or an airport to traffic. |
| `CLOSES_BORDER` | A state closes its border or a crossing with another. |
| `BLOCKS_AID` | Humanitarian aid is stopped from entering a place. |

## COERCES

A coercive measure that was imposed, not only warned of: sanctions, embargoes, seizures, arrests, raids and searches, demolitions, expulsions, violent repression or cyberattacks. Summoning another state's ambassador, or lodging a formal protest, counts for the state that does it.

| Narrower relation | What it means |
|---|---|
| `CYBER_ATTACKS` | Cyberattack, hack, jamming or GPS spoofing. |
| `EVACUATES` | An army orders civilians to leave a place, or a state evacuates its people or staff from it. |
| `DEMOLISHES` | Homes, buildings or villages are demolished or razed by a force. |
| `SEIZES_VESSEL` | A ship is boarded and taken under control, or forced to a port. |
| `BOARDS` | A ship is boarded or inspected and then let go. |
| `CHARGES_FEE` | A transit fee, toll or permit is imposed on ships or flights using a route. |
| `SANCTIONS` | Sanctions imposed on a state, company, ship or person. |
| `DESIGNATES` | A group or state is listed as terrorist, or put on a blacklist. |
| `EMBARGOES` | An arms, oil or trade embargo or an export ban. |
| `IMPOSES_TARIFF` | Tariffs or trade restrictions imposed or raised. |
| `FREEZES_ASSETS` | Assets or reserves frozen. |
| `SEIZES_ASSETS` | Assets, cargo, oil or property confiscated. |
| `EXPELS_DIPLOMATS` | Diplomats or an ambassador expelled or declared persona non grata. |
| `SUMMONS` | An ambassador or envoy is summoned, or a formal protest is lodged. |
| `ARRESTS` | Named people or members of a group are arrested or detained. |
| `CHARGES` | A person is indicted or charged. |
| `CONVICTS` | A person is convicted or sentenced. |
| `EXECUTES` | A prisoner is executed. |
| `DEPORTS` | People are deported or expelled from a country. |
| `EXTRADITES` | A person is extradited or handed over. |
| `ISSUES_WARRANT` | An arrest warrant is issued, including by an international court. |
| `BANS` | A party, organisation, outlet, platform or person is banned, or barred from entry. |
| `RESTRICTS_VISAS` | Visa bans or travel restrictions on officials or nationals. |
| `CRACKS_DOWN` | Security forces use force on protesters or carry out mass arrests. |
| `RAIDS_PREMISES` | Police or security forces raid or search homes, offices or camps. |
| `CUTS_SUPPLY` | Gas, oil, electricity, water or internet is cut off. |
| `CUTS_AID` | Aid, funding or arms deliveries are suspended or cut. |
| `DECLARES_EMERGENCY` | State of emergency, martial law or curfew declared. |
| `NATIONALISES` | A company or asset is nationalised or expropriated. |
| `SUSPENDS_MEMBER` | An organisation suspends or expels a member. |
| `REFERS_TO_COURT` | A case is filed with or referred to a court or tribunal. |
| `ANNEXES` | A state annexes or applies its sovereignty to territory. |
| `HALTS_EXPORTS` | Exports of oil, gas, grain or goods are halted or banned. |

## DE_ESCALATES

People or property are released, sanctions or a blockade are eased, inspectors are accepted, or a force demobilises, retreats or surrenders. The absence of news is not de-escalation.

| Narrower relation | What it means |
|---|---|
| `WITHDRAWS_FROM` | Ground forces leave a named place they held or operated in. |
| `SURRENDERS_TO` | A force, unit or garrison surrenders. |
| `RELEASES_VESSEL` | A seized or detained ship or its crew is released. |
| `REOPENS_ROUTE` | A strait, canal, border crossing or road is reopened. |
| `REOPENS_AIRSPACE` | Airspace or an airport reopens. |
| `LIFTS_SANCTIONS` | Sanctions lifted, waived, suspended or relief issued. |
| `CUTS_TARIFF` | Tariffs or trade restrictions lowered or removed. |
| `REOPENS_BORDER` | A border or crossing reopens. |
| `RESUMES_SUPPLY` | Gas, oil, electricity, water or internet supply resumes. |
| `RELEASES` | Prisoners, detainees or hostages are freed. |
| `COMPLIES_WITH` | A side carries out a step it agreed to: handover, pullback, payment. |
| `ALLOWS_AID` | A side lets aid in or opens a corridor. |
| `HALTS_STRIKES` | A side pauses or stops its attacks. |
| `DISARMS` | A group hands over weapons, disbands or demobilises. |
| `ACCEPTS_INSPECTIONS` | Inspectors or monitors are admitted. |
| `EASES_RESTRICTIONS` | A blockade, curfew or restriction is eased or lifted. |
| `PARDONS` | A pardon or amnesty is granted. |
| `HALTS_NUCLEAR_WORK` | Enrichment or other nuclear work is paused or capped. |
| `RESUMES_EXPORTS` | Exports of oil, gas, grain or goods restart. |

## INSURES

Insurance cover or premiums for a named party, vessel or route are provided, withdrawn or changed.

## MEDIATES

A party acts, or explicitly offers to act, as an intermediary between others.

## NEGOTIATES_WITH

The parties consult, speak, meet, visit, host or negotiate, or one explicitly says it intends to. A summons to deliver a protest is `COERCES`.

| Narrower relation | What it means |
|---|---|
| `MEETS` | Leaders or officials of two sides meet in person, named or not, also at a summit or on its sidelines. |
| `SPEAKS_WITH` | Named officials speak with each other, by telephone or video call, or are reported to have spoken without saying how. |
| `VISITS` | An official travels to another country or to a named place on an official visit. |
| `HOSTS` | A state hosts talks, a summit or a visit; the venue is the place. |
| `HOLDS_TALKS` | Delegations of two sides hold a round of negotiations, direct or indirect. |
| `SENDS_MESSAGE` | A letter, message or proposal text is passed, directly or through a go-between. |
| `PROPOSES` | A plan, offer or draft is put forward. |
| `OFFERS_TALKS` | A side says it is ready or willing to talk. |
| `INVITES` | An invitation to visit, to talks or to a summit. |
| `ATTENDS` | An official attends a summit, conference, ceremony or dinner; the `tail` is the host or the event. |
| `RESUMES_TALKS` | Suspended talks restart. |
| `APPOINTS_ENVOY` | An envoy, negotiator or ambassador is named. |
| `APPLIES_TO_JOIN` | A state applies or is invited to join an organisation or alliance. |

## OPERATES

Transit or activity at a named route or facility is run, suspended or resumed.

## PROTECTS

Military protection, escort, patrol or air defence for a named party or asset.

| Narrower relation | What it means |
|---|---|
| `ESCORTS` | Warships escort or convoy merchant ships. |

## REJECTS

Talks or an agreement are rejected, negotiations are halted, or diplomatic relations are reduced or broken.

| Narrower relation | What it means |
|---|---|
| `RECALLS_AMBASSADOR` | A state recalls its own ambassador. |
| `SEVERS_RELATIONS` | Diplomatic relations cut or downgraded, an embassy closed. |
| `BLOCKS` | A state vetoes or blocks a decision, accession, loan or sale inside an organisation. |
| `SKIPS` | An official stays away from or boycotts a meeting or summit. |
| `SUSPENDS_TALKS` | Talks are cancelled, postponed, suspended or collapse. |
| `WITHDRAWS_RECOGNITION` | Recognition is withdrawn. |
| `ENDS_CEASEFIRE` | A ceasefire is declared over or collapses. |
| `WITHDRAWS_FROM_AGREEMENT` | A state leaves or suspends a treaty, deal or organisation. |
| `VETOES` | A leader vetoes a law, or a permanent member vetoes a resolution. |
| `EXPELS_INSPECTORS` | Inspectors are expelled or cooperation with the watchdog is suspended. |

## REROUTES

Shipping or transport is diverted away from a named route or waterway.

## SUPPORTS

Explicit economic, military or intelligence cooperation, aid or arms. Being allies is not enough.

| Narrower relation | What it means |
|---|---|
| `ENDORSES` | Public political backing for a leader, candidate, plan or claim. |
| `SUPPLIES_ARMS` | Weapons or ammunition are delivered or pledged. |
| `APPROVES_ARMS_SALE` | An arms sale or transfer is approved or licensed. |
| `FUNDS` | A loan, grant, budget support or financial aid. |
| `SENDS_AID` | Humanitarian aid is sent or delivered. |
| `SHARES_INTELLIGENCE` | Intelligence, targeting data or satellite imagery is provided. |
| `TRAINS` | Troops or pilots of another side are trained. |
| `DEPLOYS_IN_SUPPORT` | Troops, advisers, aircraft or air defences are sent to help another side. |
| `GUARANTEES_SECURITY` | A security guarantee or commitment to defend is given. |
| `SHELTERS` | Asylum or refuge is given to a person or group. |
| `STATE_INVESTS_IN` | A state or state fund pledges or makes an investment in another country. |
| `BUYS_FROM` | A state agrees to buy oil, gas, arms or aircraft from another. |

## THREATENS

A threat or an ultimatum, or military pressure shown through an alert, a show of force or a mobilisation. A threat to strike is not a strike.

| Narrower relation | What it means |
|---|---|
| `VIOLATES_AIRSPACE` | Drones, aircraft or balloons enter another state's airspace without striking. |
| `ADVANCES_ON` | Ground forces move toward or gain ground near a named place without entering it. |
| `DEPLOYS_TO` | Troops, warships, carriers or aircraft are sent to a named place or region. |
| `MOBILISES` | Call-up of reservists, conscription drive or general mobilisation. |
| `HARASSES_VESSEL` | A ship is approached, hailed, shadowed or given warning shots. |
| `ISSUES_ULTIMATUM` | A demand with a stated deadline. |
| `WARNS` | A warning of consequences short of a threat; a travel warning or advice to citizens to leave. |
| `AUTHORISES_FORCE` | A cabinet, parliament or leader authorises or orders military action not yet carried out. |
| `DECLARES_WAR` | A formal declaration of war or of a state of war. |
| `RAISES_ALERT` | Forces put on higher alert or readiness. |
| `CONDUCTS_EXERCISE` | Military exercise or drill held. |
| `TESTS_MISSILE` | A test launch of a ballistic, cruise or anti-ship missile. |
| `TESTS_NUCLEAR` | A nuclear test, or a test of a nuclear-capable delivery system announced as such. |
| `SHOWS_FORCE` | Bomber flights, carrier passage, fly-bys or patrols meant as a signal. |
| `BUILDS_UP` | Forces mass near a border, coast or front. |
| `DEMANDS` | A formal demand without a deadline. |
| `INVOKES` | A treaty article or mechanism is invoked: NATO Article 4 or 5, snapback, a mutual-defence clause. |
| `CLAIMS_TERRITORY` | A state formally claims territory or publishes a map claiming it. |
| `ENRICHES` | Uranium enrichment level, stockpile or centrifuge capacity is raised or reported. |
| `RESUMES_NUCLEAR_WORK` | Enrichment or other nuclear work restarts. |
