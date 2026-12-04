# LDA topics: top words and the paragraphs that score highest on each

LDA only outputs word lists; any topic *name* is a human interpretation. Read the examples to check it.
*Frequent* = highest p(word | topic). *Distinctive* = Sievert & Shirley relevance (lambda = 0.6),
which down-weights words that are common in every topic.

## T0
**Frequent:** new, city, state, york, committee, hold, bill, house, meeting, party  
**Distinctive:** city, state, new, york, committee, bill, party, hold, meeting, house  
Top-200 paragraphs come mostly from: 1860s (57), 1890s (29), 1870s (27)

- (1860s, 73%) The receipts of the principal kinds of Produce since our last have been NUM bbls. Ashes, NUM bbls. Flour, NUM bbls. Corn Meal, NUM bushels Wheat, NUM bushels Corn, NUM bushels Barley, NUM bushels Oats, NUM bushels Peas, 
- (1860s, 73%) The receipts of the principal kinds of Produce, since our last, have been: NUM bbls. Ashes, NUM bbls. Flour, NUM bbls. Cornmeal, NUM bushels Wheat, NUM bushels Corn, NUM bushels Rye, NUM bushels Barley NUM bushels Oats, 
- (1860s, 73%) The reported receipts of the principal kinds of Produce since our last, have been,NUM bbls. Ashes, NUM bbls. Flour, NUM bbls. Corn Meal, NUM bushels Wheat. NUM bushels Corn, NUM bushels Ryed, NUM bushels Barley, NUM bush
- (1860s, 73%) The reported receipts of the principal kinds of Produce since our last have been, NUM bbls. Ashes, NUM bbls. Flour, NUM bbls. Corn Meal, NUM bushels Wheat, NUM bushels Corn, NUM bushels Barley, NUM bushels Oats, NUM bush
- (1860s, 73%) The reported receipts of the principal kinds of Procuce since our last have been NUM bbls. Ashes, NUM bbls. Flour, NUM bbls Corn. Meal, NUM bushels Wheat, NUM bushels Corn, NUM bushels Rye, NUM bushels Oats, NUM bushels 
- (1860s, 73%) The reported receipts of the principal kinds of Produce since our last have been: NUM bbls. Ashes, NUM bbls. Flour, NUM bushels Wheat, NUM bushels Corn, NUM bushels Rye, NUM bushels Barley, NUM bushels Oats, NUM bushels 

## T1
**Frequent:** new, york, times, school, editor, university, college, art, hall, music  
**Distinctive:** times, school, editor, new, york, university, art, college, hall, music  
Top-200 paragraphs come mostly from: 1850s (30), 2010s (22), 1940s (18)

- (1850s, 57%) To the Editor of the New-York Daily Times: SIR: I take the liberty of a three years' subscriber and constant reader of your DAILY, to call your attention, and that of the public, to the repeated instances of hack imposit
- (1930s, 56%) The Metropolitan Museum of Art will open tomorrow an exhibition of the work of students of the art classes of the WPA adult education program of the Board of Education. More than NUM pieces will be on view in one
- (1970s, 52%) Miss Wendy Meri Scheler, a graduate of Goucher College and a member of Phi Beta Kappa, was married yesterday noon to Kenneth Michael Borow, also a member of Phi Beta Kappa and a graduate of Johns Hopkins University. Rabb
- (2000s, 51%) Here is a selective listing by critics of The New York Times of new or noteworthy art, design and photography exhibitions at New York museums and art galleries this weekend. Addresses, unless otherwise noted, are in Manh
- (1970s, 49%) Fifty years ago, on MONTH NUM, NUM, the Museum of Modern Art opened its first exhibition, and it will observe this anniversary by displaying its permanent collection and other current exhibitions on MONTH NUM. On that da
- (2010s, 48%) SHAHON--Dr. Donald B.,NUM, adored husband of the late Selma Shahon, passed away peacefully surrounded by his family MONTH NUM, NUM. Dr. Shahon was a distinguished physician, accomplished surgeon and clinical instructor o

## T2
**Frequent:** die, late, home, daughter, son, john, wife, friend, family, love  
**Distinctive:** die, late, daughter, son, home, wife, friend, robert, love, bear  
Top-200 paragraphs come mostly from: 2010s (106), 2000s (56), 1990s (31)

- (2000s, 75%) STEIN-Harry B. Passed away on MONTH NUM, NUM. Beloved husband of Helen (nee Fischbach). Devoted father of Juliet Stein, Susan and Martin Danoff, Nina and Irwin Wolf. Cherished grandfather of Linda and Michael Perrella, D
- (2000s, 75%) DONEGER--Helen S. On MONTH NUM, NUM. Devoted wife of the late Morton. Beloved mother of Alan and Myra. Loving grandmother of Morgan. Dear sister of Robert and the late Irving and Charles. Adored aunt of many. Service Fri
- (2000s, 72%) LUCE-Elisabeth Root, NUM. Died on Wednesday, MONTH NUM, in Palm Beach, Florida. Devoted daughter of Peter Paul Luce and Margaret Hamilton Howe, mother of Henry Luce Hagenbuch, Hunter Blackwood Hagenbuch and Hilary Winter
- (2010s, 70%) RAPPAPORT--Stanley. The partners and staff of Rochlin Greenblatt Gallo LLP mourn the passing of our dear friend Stanley Rappaport. Our sincerest condolences to his wife Beatrice, children Danny and Ronda and his daughter
- (2010s, 69%) ROTHOLZ--William (Vevy), MONTH NUM, NUM - MONTH NUM, NUM. Beloved husband of Rina nee Chelouche, loving father of David Rotholz (Kathy Paddor-Rotholz), Ruth van Eck-Rotholz (the late Torild van Eck), and Susan Rotholz (E
- (2010s, 69%) GELLER--Martin J.,NUM. Died MONTH NUM, NUM, peacefully at his home in Florida. He leaves behind his beloved wife Miriam of NUM years. Cherished father to Carol, Paul, and Marlene (Richard). Loving grandfather to Alan and

## T3
**Frequent:** court, case, judge, charge, supreme, trial, justice, district, commissioner, law  
**Distinctive:** court, case, judge, supreme, trial, justice, charge, file, commissioner, suit  
Top-200 paragraphs come mostly from: 1870s (43), 1850s (28), 1860s (28)

- (1870s, 62%) THE LAW COURTS FOR MONTH. During tins month an Oyer and Terminer will be held by Judge INGRAHAM in connection with the Supreme Court Circuit, Part I. By order of the presiding Judge, no Circuit Calendar has boon made out
- (1870s, 55%) Chief-Justice Davis and Judges Brady and Ingalls, in the Supreme Court, General Term, yesterday heard argument on the appeal from the order of the Surrogate dismissing the petition of James Bailey, who claims that he is 
- (1850s, 48%) SUPREME COURT.--Special Term. Before Chief Justice Edmonds. The People on the information of William B. Reynolds against Azarah C. Flagg, Comptroller -- Argument of Mr. Cutting Argument in the Mandamus Case of Wm.B. REYN
- (1870s, 46%) The suit of Mrs. Elizabeth McCall against James Lorimer Graham was argued before Judge Lawrence, in Supreme Court, Chambers, yesterday on a motion to vacate the order of arrest against the defendant. The action is brough
- (2000s, 46%) The United States Court of Appeals for the Second Circuit yesterday ordered the trial judge in the Abner Louima case to consider what defense lawyers claim is evidence that proves one of the officers convicted in the cas
- (1970s, 46%) SCHENECTADY, N.Y., MONTH NUM(AP)-- State Supreme Court Justice William Quinn pleaded guilty today to a charge of driving while intoxicated. Judge Henry LeClair of Glenville revoked Justice Quinn's license and ordered him

## T4
**Frequent:** united, president, washington, states, american, government, war, country, general, london  
**Distinctive:** united, president, states, washington, american, government, war, london, country, general  
Top-200 paragraphs come mostly from: 1940s (32), 1950s (29), 1980s (24)

- (1990s, 72%) Serbian Forces Warned President Bush has warned Serbs that the United States is ready to use force if unrest spreads to an ethnic Albanian corner of Serbia. Page ANUM. Concessions on Arms Pact In a push to conclude a nuc
- (2000s, 71%) WASHINGTON, MONTH NUM -- Following are key judgments from a MONTH NUM National Intelligence Estimate, "Iran: Nuclear Intentions and Capabilities," as declassified and released Monday by the office of the director of nati
- (1960s, 71%) BRUSSELS, Belgium, MONTH NUM --Belgian and Dutch resistance to the French proposal for a European political treaty hardened today in reaction to President de Gaulle's insistence that it should produce a confederation of 
- (1950s, 69%) WASHINGTON, MONTH NUM -- The foreign ministers of Britain, France and the United States proposed tonight that the foreign minister of the Soviet Union join them in a four-power conference early in the autumn to discuss r
- (1960s, 69%) UNITED NATIONS, N.Y., MONTH NUM -- Britain and Canada announced today their support of a Latin-American proposal under which the General Assembly would ask members of the Organization of American States to help settle th
- (1970s, 68%) The Security Council decided unanimously to ask member countries of the United Nations to give "material" assistance to Mozambique to help it defend itself against attacks by forces of Rhodesia's white-minority Governmen

## T5
**Frequent:** street, morning, evening, place, man, afternoon, west, church, police, avenue  
**Distinctive:** street, morning, evening, place, west, church, afternoon, avenue, police, brooklyn  
Top-200 paragraphs come mostly from: 1850s (50), 1860s (38), 1870s (31)

- (1870s, 70%) George S. Stoughton, the Superintendent of the Phelps Newsboys' Lodging-house, at No. NUM East Thirty-fifth-street, was assaulted yesterday morning in his office by William Merritt, a young man employed about the place a
- (1870s, 62%) A large number of very influential persons assembled yesterday afternoon at the corner of Fifth-avenue and Fifth-fifth-street, to take part in the ceremonies of laying the corner-stone of the new Fifth-avenue Presbyteria
- (1870s, 62%) Sixteen first-class dwellings, north-west corner of Fifty-sixth-street and Avenue A, NUM by NUM, basement and three stories; BLESSON BOLRATH, owners. Six first-class dwellings north-west corner of Lexington-avenue and Si
- (1860s, 62%) John Guest vs. John Hear. Plaintiff, on Sunday evening, went into defendant's grocery store, corner of Thirtieth-street and Ninth-avenue, for some beer. Defendant's dog, being then unchained, seized the plaintiff by the 
- (1850s, 61%) The opening meeting of an intended series of Temperance meetings of the Metropolitan Police in the eastern section of the City was held last evening in the Allen-street Church. Captains DE CAMP, of the Fourth Precinct, S
- (1880s, 60%) An alarm was given at NUM o'clock yesterday morning for a fire which broke out suddenly in a toilet room on the top floor of the fivestory tenement house NUM East One Hundred and Fifth-street, which is occupied by twelve

## T6
**Frequent:** good, night, come, know, old, play, season, man, game, life  
**Distinctive:** good, play, come, season, know, game, win, little, life, night  
Top-200 paragraphs come mostly from: 1960s (26), 1950s (26), 1980s (24)

- (1960s, 63%) BOSTON, MONTH NUM The Boston University Terriers, paced by Fred Bassi scored an impressive NUM-NUM victory over Army tonight before NUM jubilant fans at Boston Arena. Bill Riley, a nephew of the Army coach, Jack Riley, s
- (2000s, 63%) It was NUM and the worst start of Orlando Hernandez's career. It also could have been the best thing that happened to him. Their lineup stocked with left-handed hitters, the Anaheim Angels peppered El Duque for NUM hits 
- (2000s, 63%) Anyone but a Red Sox fan would think things were looking pretty grim right now. Losing the first two games in the playoff series to -- who else -- the Yankees. Losing, at least for the time being, a star
- (1970s, 63%) STRATFORD, Conn. There is a pure magic to Shakespeare's last plays, an autumnal glory, that has never really been matched, except perhaps in the final quartets of Beethoven, where all passion seems spent and the artist i
- (1870s, 62%) TOMATO SOUP. To one quart of tomatoes add two quarts of water; boil one half-hour; then add one quart of milk, a small piece of butter, rolied crackers to thicken, salt and pepper. A small pinch of soda may be
- (2010s, 62%) PARAMUS, N.J. - The beginning of the FedEx Cup playoffs means different things to different players. Some of the major players have their eye on the $NUM million jackpot at the end of the final playoff event, while other

## T7
**Frequent:** long, leave, island, arrive, new, line, mile, san, railroad, car  
**Distinctive:** leave, long, island, arrive, line, mile, san, ship, train, water  
Top-200 paragraphs come mostly from: 1850s (52), 1880s (34), 1870s (23)

- (1870s, 68%) The steam-ship MONTH Andre, from Antwerp for this port, went ashore on Sunday, at NUM P. M., at Romer Shoals, situated in the Lower Bay, midway between Sandy Hook and Coney Island. The vessel was hard aground and in a
- (1850s, 60%) About NUM o'clock this morning the Express train of cars from New-York came in collision with a rock that would probably weigh two tons, lying on the track about half way between Oxford and Chester. This rock was thrown 
- (1890s, 58%) MIDDLETOWN, N.Y., MONTH NUM. -- There are about forty-five pyroligneous or wood-acid factories planted along the trout streams which form the upper waters or tributaries of the Neversink, Delaware, and Susquehanna Rivers
- (1880s, 57%) The Norwegian steamship Stamford, which arrived yesterday from Baracoa, brought the crew of the schooner Eddie Huck, of Philadelphia, which was abandoned in a waterlogged condition on MONTH lO, in latitude NUM NUM' and l
- (1880s, 56%) The signal of a flagman, acted upon at the same time by the engineers of two distinct trains, at an early hour yesterday morning, in a depot-yard near the Long Branch station, brought about a collision on the Long Branch
- (1950s, 56%) Gloucester-bound after an eighteen-month cruise around the world, the brigantine Yankee sailed through the Narrows and up the East River into Long Island Sound yesterday, her billowing white sails and slim spars a compel

## T8
**Frequent:** net, assembly, share, cleveland, earn, loss, japan, invite, walter, relative  
**Distinctive:** assembly, earn, cleveland, net, invite, walter, japan, democrat, jean, democrats  
Top-200 paragraphs come mostly from: 1980s (138), 1990s (34), 1850s (11)

- (1980s, 71%) *NUM*** COMPANY REPORTS ** *NUM*MAGICSILK INC (AMEX) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc bNUM cNUM Share earns .NUM .NUM Shares outst NUM NUM NUMmo rev NUM NUM Net inc bNUM cNUM Share earns .NUM .NUM
- (1980s, 70%) *NUM*** COMPANY REPORTS ** *NUM* Shearson Lehman Hutton Holdings (NYSE) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc bNUM NUM Share earns .NUM .NUM Shares outst NUM NUM NUMmo rev NUM NUM Net inc bNUM NUM Share
- (1980s, 69%) *NUM*** COMPANY REPORTS ** *NUM*WESTERN DIGITAL CORP (AMEX) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc bNUM cNUM Share earns .NUM .NUM NUMmo rev NUM NUM Net inc bNUM cNUM Share earns NUM .NUM Shares outst NUM
- (1980s, 69%) *NUM*** COMPANY REPORTS ** *NUM*TEMPLETON ENERGY INC (OTC) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc NUM bNUM Share earns .NUM - Shares outst NUM NUM Yr rev NUM NUM Net inc NUM bNUM Share earns .NUM
- (1990s, 69%) *NUM*** COMPANY REPORTS ** *NUM* Penril (AMEX) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc NUM cNUM Share earns .NUM .NUM NUMmo rev NUM NUM Net inc bNUM cNUM Share earns .NUM .NUM Shares outst NUM NUM
- (1980s, 68%) *NUM*** COMPANY REPORTS ** *NUM* Offshore Logistics Inc (OTC) Qtr to MONTH NUM NUM NUM Revenue NUM NUM Net inc NUM NUM Share earns .NUM .NUM Yr rev NUM NUM Net inc bNUM cNUM Share earns .NUM NUM Shares outst

## T9
**Frequent:** company, report, business, new, bank, stock, market, price, chicago, large  
**Distinctive:** company, business, bank, stock, market, price, report, increase, chicago, cent  
Top-200 paragraphs come mostly from: 1950s (34), 1930s (32), 1970s (27)

- (1980s, 72%) Major oil refiners yesterday announced increases in wholesale heating oil prices ranging from one-half cent a gallon to NUM cents a gallon. The companies attributed the increases to recent sharp rises in heating oil pric
- (2000s, 70%) New Zealand's annual trade deficit unexpectedly widened in MONTH as purchases of oil and aircraft increased imports to an eight-month high. The merchandise trade gap was NUM billion New Zealand dollars ($NUM billion) in 
- (1980s, 69%) Interest rates fell slightly for short-term Treasury securities but rose a bit for long-term bonds in quiet trading yesterday as market participants focused on new offerings of Treasury notes and bonds totaling $NUM bill
- (1980s, 68%) The Westinghouse Electric Corporation today reported that third-quarter net income rose NUM percent, to $NUM million, or NUM cents a share, compared with $NUM million, or NUM cents a share, in the NUM quarter. Sales edge
- (1970s, 68%) The Magnavox Company's first-quarter net profit fell to less than half of its earnings in the same period last year. Profits for the quarter were $NUM, or NUM cents a share, compared with $NUM, or NUM cents a share, in
- (1980s, 67%) Interest rates on both fixed-rate and adjustable mortgages fell slightly from early MONTH to early MONTH, the Federal Home Loan Bank Board reported yesterday. But economists said the changes were too small to be signific
