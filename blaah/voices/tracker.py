"""Online speaker clustering, conversational name cues, and voiceprint matching."""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable
from urllib.parse import quote, unquote

import numpy as np

from ..config import SpeakersCfg
from .base import VoiceModel, VoiceTuning

W_SELF, W_ADDRESS, W_THANKS, W_NOT, W_PRINT, W_SOURCE = 3.0, 2.0, 2.0, -2.0, 3.0, 1.0
MIN_SCORE = 2.0
HANDOFF_MAX_SEGMENTS = 4
MIN_DICTIONARY_CHECK = 5

NOT_NAMES = set(
    """
    okay ok so and but now next then well yes yeah yep no nope sure great good fine right alright
    thanks thank cheers sorry hi hello hey morning afternoon evening everyone everybody all guys folks team
    agreed perfect cool nice exactly absolutely definitely totally honestly basically actually anyway also
    just maybe please wait hmm um uh oh ah look listen first last finally today tomorrow yesterday
    monday tuesday wednesday thursday friday saturday sunday january february march april may june july
    august september october november december q1 q2 q3 q4 i we you they he she it this that there here
    what why how when where who which yes indeed true sounds lovely brilliant awesome super fantastic
    noted done correct sure question questions update updates hold over go let let's
    a an the to of in on at by for with from as is are was were be been am do does did have has had
    not nor or if than too very can could will would shall should might must need yet still even
    only once both each every any some more most much many few less such same other another
    again ever never always often soon later early late away back down off out up into onto upon
    about above after before below between during until while since though although because unless
    one two three four five six seven eight nine ten half part side kind sort lot bit way time day
    week month year thing things point idea plan step work job role team call talk chat meeting
    deal fair true real sure fine cool nice glad happy sad bad best better worse worst big small
    new old long short high low full open close clear quick fast slow easy hard free busy ready
    yes yeah yup okay hmm huh wow ooh oops ugh shh mhm uh-huh
    see say said tell told ask asked know knew think thought feel felt mean meant want wanted
    make made take took give gave get got put keep kept come came show try tried use used
    move send sent read run ran pay paid set start stop turn leave left call called
    """.split()
)

# Cross-platform fallback dictionary words (excludes ambiguous first names like Mark, Grace, Will).
BUILTIN_EVERYDAY_WORDS = set(
    """
    about above accept access account across action active actual actually added addition address
    admin adopt advance advice affair affect afford afraid after again against agency agenda agent
    agree ahead alarm alert alive allow almost alone along already also alter always amazing
    amount anchor angle angry animal annual another answer anyway apart appear apply approach
    approve april area argue arise armed around arrange arrest arrive article artist aside
    aspect assess asset assign assist assume assure attach attack attempt attend attention
    august author auto autumn avail average avoid awake award aware awful
    background backup balance bandwidth banner barely barrel barrier base basic basically basis
    batch battle beach bear beat beauty became because become before began begin beginning
    behind being belief believe belong below beneath benefit beside besides better between
    beyond bicycle billion binary bind biology bird birth black blade blame blank blast bleed
    blend bless blind block blood bloom blow blue board boast boat body boil bold bomb bond
    bone bonus book boom boost boot border bore born borrow boss both bother bottle bottom
    bought bounce bound bow bowl box brain branch brand brave bread break breakfast breath
    breathe breed brick bridge brief bright bring broad broke broken brother brought brown
    brush bubble bucket budget build building built bulk bullet bunch bundle burden burn
    burst bury bus bush business busy butter button buyer
    cabin cable cache cage cake calculate calendar call calm came camera camp campaign campus
    cancel cancer candidate candle candy canvas cap capable capacity capital captain capture
    car carbon card care career careful carefully cargo carpet carry cart case cash cast
    castle casual catch category cattle cause caution cave cease ceiling celebrate cell center
    central century certain certainly chain chair chairman challenge chamber champion chance
    change channel chaos chapter character charge charity chart chase cheap cheat check
    cheek cheer cheese chemical chest chicken chief child childhood children chill chin chip
    chocolate choice choose chose chosen church circle circuit circumstance citizen city civil
    claim class classic clean clear clearly clerk click client climate climb clinic clock
    close closely closer closest cloth clothes cloud club clue cluster coach coal coast coat
    code coffee coil coin cold collapse collar collect college colony color column combine
    come comedy comfort command comment commerce commercial commit committee common
    communicate community company compare compete compile complain complete completely
    complex comply component compose compound compute computer concentrate concept concern
    concert conclude concrete condition conduct confer conference confess confidence confirm
    conflict conform confuse connect conscious consensus consent consequence consider consist
    constant construct consult consume contact contain content contest context continue
    contract contrast contribute control convert convince cook cool cooperate cope copy core
    corner corporate correct cost cotton couch could council count counter country county
    couple courage course court cousin cover cow crack craft crash crazy cream create
    creative creature credit crew cricket crime criminal crisis crisp critic critical crop
    cross crowd crucial crude cruel cruise crush crystal culture cup curious current
    currently curtain curve custom customer cycle
    daily damage damp dance danger dangerous dare dark darkness data database date daughter
    dawn dead deal dealer dear death debate debt decade decay decide decision deck declare
    decline decorate decrease dedicate deep deeply defeat defend defense deficit define
    definite definitely degree delay delete deliberate delicate deliver delivery demand
    demo democracy demonstrate denial dense deny depart department depend deploy deposit
    depth deputy derive describe desert deserve design designer desire desk desperate
    despite destroy detail detect determine develop device devil devote diagram dialogue
    diamond diary dictate die diet differ different difficult difficulty dig digital dignity
    dimension diminish dinner direct direction directly director dirt dirty disagree
    disappear disappoint disaster disc discipline disclose discount discover discovery
    discuss discussion disease dish disk dismiss display dispute distance distant distinct
    distribute district disturb dive diverse divide dividend division divorce doctor
    document dog dollar domain domestic dominate donate done donor door dose double doubt
    down dozen draft drag dragon drain drama dramatic draw drawer drawing dream dress
    dried drift drill drink drive driver drop drove drown drug drum dry duck due dull dumb
    dump during dust duty dynamic
    each eager eagle ear early earn earth ease easily east eastern easy eat echo economic
    economy edge edit edition editor educate education effect effective effectively
    efficiency efficient effort egg eight either elaborate elbow elder elect election
    electric electronic element elevate eleven else email embarrass emerge emergency emotion
    emphasis emphasize employ employee employer empty enable enclose encounter encourage
    end endless endorse endure enemy energy enforce engage engine engineer enhance enjoy
    enormous enough ensure enter enterprise entertain entire entirely entitle entity
    entrance entry envelope environment equal equally equip equipment equivalent era erase
    error escape especially essay essential establish estate estimate eternal ethic ethnic
    evaluate even evening event eventually ever every everybody everyday everyone
    everything everywhere evidence evil exact exactly exam examine example exceed
    excellent except exception exchange excite exclude excuse execute executive exercise
    exhibit exist existence exit expand expect expense expensive experience experiment
    expert explain explode explore export expose express extend extension extent external
    extra extraordinary extreme extremely eye
    fabric face facility fact factor factory faculty fade fail failure faint fair fairly
    faith fall false fame familiar family famous fan fancy fantastic far farm farmer fashion
    fast fasten fat fatal fate father fault favor favorite fear feature federal fee feed
    feel feeling fellow female fence festival fetch fever few fiber fiction field fierce
    fifteen fifth fifty fight figure file fill film filter final finally finance financial
    find finding fine finger finish fire firm firmly first fiscal fish fist fit five fix
    fixed flag flame flash flat flavor flaw flee fleet flesh flex flight flip float flock
    flood floor flour flow flower fluid flush fly foam focus fog fold folk follow following
    fond food fool foot football forbid force forecast foreign forest forever forget
    forgive fork form formal format former formula forth fortune forty forward fossil
    foster found foundation founder four fourth fraction fragile frame framework frank free
    freedom freely freeze frequent frequently fresh friend friendly friendship fright frog
    from front frost frown frozen fruit frustrate fry fuel full fully fun function fund
    fundamental funeral funny fur furniture further furthermore future
    gain galaxy gallery game gang gap garage garbage garden garlic gas gate gather gauge
    gave gaze gear gender general generally generate generation generous genius gentle
    gently genuine gesture get ghost giant gift giggle girl give given glad glance glass
    glimpse global globe gloom glory glove glow glue goal goat god gold golden golf gone
    good goodbye goods goose gorgeous gospel got govern government governor grab gradual
    gradually graduate grain grand grandfather grandmother grant grape graph grasp grass
    grateful grave gravity gray great greatly green greet grief grill grin grind grip
    grocery groom gross ground group grow growth guarantee guard guess guest guide
    guilty guitar gulf gun gut guy gym
    habit habitat hair half hall halt hammer hand handle hang happen happily happy harbor
    hard hardly hardware harm harmony harsh harvest haste hat hate haul have hazard head
    headline headquarters heal health healthy heap hear hearing heart heat heaven heavy
    heel height held helicopter hell hello helmet help helpful hence her herb herd here
    heritage hero hesitate hide high highlight highly highway hill him himself hint hip
    hire his historian historic historical history hit hobby hold holder hole holiday
    hollow holy home honest honestly honey honor hook hope horizon horn horror horse
    hospital host hot hotel hour house household housing how however huge human humor
    hundred hung hunger hungry hunt hurry hurt husband
    ice icon idea ideal identical identify identity idle ignore ill illegal illness
    illustrate image imagine immediate immediately immense impact implement imply import
    importance important impose impossible impress impression improve improvement impulse
    inadequate incentive incident include including income incorporate increase indeed
    independent index indicate individual indoor induce industry inevitable inevitably
    infant infect inflation influence inform information ingredient inhabit initial
    initially initiate initiative inject injure injury inner innocent input inquire
    inquiry insect insert inside insist inspect inspire install instance instant instead
    instinct institute institution instruct instruction instrument insult insurance intact
    integrate intellect intellectual intelligence intelligent intend intense intensity
    intent intention interact interest interested interesting interior internal
    international internet interpret interrupt interval intervene interview intimate into
    introduce introduction invade invalid invent invest investigate investment investor
    invite involve inward iron island isolate issue item itself
    jacket jail jam january jar jaw jazz jeans jelly jerk jet jewel job join joint joke
    journal journalist journey joy judge judgment juice july jump june jungle junior junk
    just justice justify
    keen keep kept kernel kettle key keyboard kick kid kill killer kind kindly king kingdom
    kiss kit kitchen kite knee kneel knew knife knight knock knot know knowledge known
    label labor laboratory lack ladder lady laid lake lamb lamp land landing landscape lane
    language lap large largely laser last late lately later latest latter laugh launch
    laundry lava law lawn lawsuit lawyer lay layer lazy lead leader leadership leading
    leaf league lean leap learn learned learning least leather leave lecture led left leg
    legacy legal legend legislation legitimate leisure lemon lend length lens less lesson
    let letter level liberal liberty library license lid lie life lift light like likely
    likewise limit limitation limited line linear link lion lip liquid list listen literal
    literally literary literature little live lively liver living load loan lobby local
    locate location lock lodge log logic logical lonely long look loop loose lose loss
    lost lot loud loudly lounge love lovely lover low lower loyal luck lucky luggage lump
    lunch lung luxury
    machine mad magazine magic magnet magnitude maid mail main mainly maintain maintenance
    major majority make maker makeup male mall mammal manage management manager mandate
    manner manual manufacture manufacturer many map marble march margin marine mark
    market marketing marriage married marry mask mass massive master match mate material
    math matter mature maximum may maybe mayor maze meal mean meaning meaningful meanwhile
    measure measurement meat mechanic mechanism medal media medical medicine medium meet
    meeting melt member membership memory mental mention menu merchant mercy mere merely
    merge merit mess message metal meter method metric middle might mild mile military
    milk mill million mind mine mineral minimal minimum minister minor minority minute
    miracle mirror miserable miss missile missing mission mistake mix mixture mobile mode
    model moderate modern modest modify module moist mold molecule moment Monday money
    monitor monkey monster month monthly mood moon moral more moreover morning mortal
    mortgage most mostly mother motion motivate motive motor mount mountain mouse mouth
    move movement movie much mud multiple multiply murder muscle museum music musical
    must mutual my myself mystery myth
    nail naive naked name namely napkin narrow nasty nation national native natural
    naturally nature navigate near nearby nearly neat necessary necessarily neck need
    needle negative neglect negotiate neighbor neighborhood neither nerve nervous nest
    net network neutral never nevertheless new newly news newspaper next nice nicely
    night nightmare nine nitrogen noble nobody nod noise noisy nominal none nonetheless
    noon nor norm normal normally north northern nose not notable note nothing notice
    notion noun novel november now nowhere nuclear nude number numerous nurse nut
    oak oar oath obey object objective obligation observe obtain obvious obviously occasion
    occasional occasionally occupy occur ocean october odd odds offend offense offer
    office officer official often oil okay old olive olympic omit once one onion online
    only onto open opening operate operation operator opinion opponent opportunity oppose
    opposite option orange orbit order ordinary organ organic organization organize
    orient origin original originally other otherwise ought ounce our ours ourselves out
    outcome outdoor outer outfit outlet outline output outside outstanding oven over
    overall overcome overlook overnight owe own owner ownership oxygen
    pace pack package packet pad page paid pain painful paint painter painting pair palace
    pale palm pan panel panic pant paper parade paragraph parallel parcel pardon parent
    park parking part partial partially participate particular particularly partly partner
    partnership party pass passage passenger passion passive past paste pat patch patent
    path patience patient pattern pause pave pay payment peace peaceful peak peanut pear
    peasant peculiar pedal peek peel peer pen penalty pencil pending penetrate penny
    people pepper per perceive percent percentage perception perfect perfectly perform
    performance perhaps period permanent permission permit persist person personal
    personality personally personnel perspective persuade pet petition petrol phase
    phenomenon philosophy phone photo photograph phrase physical physically physics piano
    pick picture pie piece pig pile pill pilot pin pinch pine pink pioneer pipe pistol
    pit pitch pity pixel pizza place plain plan plane planet plank plant plastic plate
    platform play player pleasant please pleasure pledge plenty plot plow plug plunge
    plural plus pocket poem poet poetry point pointed poison pole police policy polish
    polite political politician politics poll pollute pollution pond pool poor pop popular
    population porch pork port portable portion portrait pose position positive possess
    possible possibly post poster pot potato potential potentially pound pour poverty
    powder power powerful practical practically practice praise pray prayer preach
    precede precious precise precisely predict prefer preference pregnant prejudice
    preliminary premise premium prepare prescribe presence present presentation preserve
    president press pressure presumably pretend pretty prevail prevent previous
    previously price pride priest primarily primary prime primitive prince princess
    principal principle print printer prior priority prison prisoner privacy private
    privilege prize probable probably problem procedure proceed process produce producer
    product production profession professional professor profile profit program progress
    project prominent promise promote prompt proof proper properly property proportion
    proposal propose prospect protect protection protein protest proud prove provide
    provider province provision provoke psychology pub public publication publicly publish
    pudding pull pulse pump punch punish pupil purchase pure purely purple purpose
    pursue push put puzzle pyramid
    qualify quality quantity quarter queen quest question quick quickly quiet quietly quit
    quite quote
    rabbit race racial rack radar radiation radical radio rage raid rail rain rainbow raise
    rally ran ranch random range rank rapid rapidly rare rarely rat rate rather ratio
    rational raw reach react reaction read reader readily reading ready real realistic
    reality realize really realm rear reason reasonable reasonably rebel rebuild recall
    receive recent recently recipe recipient recognition recognize recommend record
    recover recovery recruit red reduce reduction refer reference reflect reflection
    reform refrigerator refuge refuse regard regarding regardless regime region regional
    register regret regular regularly regulate regulation reinforce reject relate relation
    relationship relative relatively relax release relevant reliable relief relieve
    religion religious rely remain remaining remark remarkable remedy remember remind
    remote removal remove render renew rent repair repeat repeatedly replace reply
    report reporter represent representative republic reputation request require
    requirement rescue research researcher resemble reservation reserve reside resident
    resign resist resistance resolve resort resource respect respective respectively
    respond response responsibility responsible rest restaurant restore restrain restrict
    restriction result resume retail retain retire retirement retreat return reveal
    revenue reverse review revise revive revolution revolutionary reward rhythm rib
    ribbon rice rich rid ride rider ridge ridiculous rifle right rigid ring riot rip ripe
    rise risk ritual rival river road roar roast rob rock rocket rod role roll rolling
    roman romantic roof room root rope rose rotate rough roughly round route routine
    row royal rub rubber rubbish rude rug ruin rule ruler rumor run runner running rural
    rush rust
    sacred sad sadly safe safely safety said sail sailor saint sake salad salary sale
    sales salt same sample sanction sand sandwich satellite satisfaction satisfy sauce
    save saving saw say scale scan scandal scare scared scary scatter scene schedule
    scheme scholar scholarship school science scientific scientist scope score scramble
    scratch scream screen screw script scroll scrub sculpture sea seal seam search
    season seat second secondary secret secretary section sector secure security see seed
    seek seem seen segment seize seldom select selection self sell senate senator send
    senior sense sensible sensitive sentence separate separately sequence series serious
    seriously servant serve server service session set setting settle settlement seven
    several severe severely sew sex sexual shade shadow shaft shake shall shallow shame
    shape share shark sharp sharply shatter shave she shed sheep sheer sheet shelf shell
    shelter shepherd shield shift shine shiny ship shirt shock shoe shoot shop shopping
    shore short shortage shortly shot should shoulder shout shove show shower shrink
    shrug shut shy sibling sick side sigh sight sign signal signature significance
    significant significantly silence silent silk silly silver similar similarly simple
    simply simulate simultaneous sin since sincere sing singer single sink sir sister
    sit site situation six sixth sixty size skate sketch ski skill skilled skin skip
    skirt skull sky slam slap slash slate slave sleep sleeve slice slide slight slightly
    slim slip slit slope slot slow slowly small smart smash smell smile smoke smooth
    snack snake snap snatch sneak sniff snow soak soap soar soccer social socially society
    sock socket soda soft softly software soil solar sold soldier sole solely solid
    solution solve some somebody somehow someone something sometimes somewhat somewhere
    son song soon sophisticated sore sorrow sorry sort soul sound soup source south
    southern space spare spark speak speaker special specialist species specific
    specifically specify specimen spectacle speech speed spell spend spent sphere spice
    spider spike spill spin spine spirit spiritual spit splash split spoil spoke spoken
    sponsor spoon sport spot spouse spray spread spring sprinkle spy squad square squeeze
    squirrel stab stability stable stack stadium staff stage stain stair stake stale
    stall stamp stance stand standard standing star stare stark start starter state
    statement station statistic statistical statue status stay steady steal steam steel
    steep steer stem step stereo stick sticky stiff still stimulate sting stir stitch
    stock stomach stone stood stool stoop stop storage store storm story stove straight
    strain strand strange stranger strap strategy straw strawberry stream street
    strength strengthen stress stretch strict strictly stride strike string strip stripe
    strive stroke strong strongly structure struggle stuck student studio study stuff
    stumble stump stupid style subject submit subsequent subsequently substance
    substantial subtle subtract suburb succeed success successful successfully such suck
    sudden suddenly suffer sufficient sugar suggest suggestion suicide suit suitable
    suite sulfur sum summary summer summit sun sunday sunlight sunny super superb
    superior supervise supervisor supper supplement supply support supporter suppose
    supposed supreme sure surely surface surge surgeon surgery surprise surprised
    surprising surprisingly surrender surround survey survive survivor suspect suspend
    suspicion sustain swallow swamp swan swap swarm sway swear sweat sweater sweep sweet
    swell swept swift swim swing switch sword symbol symptom system
    table tablet tackle tactic tag tail tailor take tale talent talk tall tame tan tank
    tap tape target task taste taught tax taxi tea teach teacher teaching team tear
    tease technical technique technology tedious teen teenager teeth telephone telescope
    television tell temper temperature temple temporary tempt ten tenant tend tendency
    tender tennis tense tension tent tenth term terminal terminate terms terrible
    terribly terrific territory terror test testify testimony text texture than thank
    thanks that the theater theft their theirs them theme themselves then theory therapy
    there thereby therefore these they thick thief thin thing think thinking third thirst
    thirty this thorough thoroughly those though thought thousand thread threat threaten
    three threshold threw thrill throat throne through throughout throw thrust thumb
    thunder thursday thus tick ticket tide tidy tie tiger tight tightly tile till
    timber time timeline timer timing tin tiny tip tire tired tissue title toast tobacco
    today toe together toilet token told tolerate toll tomato tomorrow ton tone tongue
    tonight too took tool tooth top topic torch tore torn toss total totally touch tough
    tour tournament toward towards towel tower town toxic toy trace track tractor trade
    tradition traditional traffic tragedy tragic trail train trainer training trait
    transfer transform transition translate transmit transparent transport trap trash
    travel tray tread treasure treat treatment treaty tree tremble tremendous trend
    trial tribe trick trigger trim trip triple triumph trivial troop trophy tropical
    trouble troubled trousers trout truck true truly trunk trust truth try tube tuck
    tuesday tug tulip tumble tumor tune tunnel turkey turn turtle twelve twenty twice
    twin twist two type typical typically
    ugly ultimate ultimately umbrella unable unaware uncle under undergo underlie
    underlying undermine understand understanding undertake undo uneasy uneven
    unexpected unfair unfortunate unfortunately unhappy uniform union unique unit unite
    united unity universe university unknown unless unlike unlikely unlimited unload
    unlock unnecessary unpleasant until unusual unwilling unwrap update upgrade uphold
    upon upper upright upset upside upstairs upward urban urge urgent usage use used
    useful user usual usually utility utilize utter utterly
    vacant vacation vacuum vague vain valid valley valuable value valve vanish vanity
    variable variation variety various vary vast vegetable vehicle veil vein velocity
    velvet vendor venture venue verb verbal verdict verify version versus vertical very
    vessel veteran via viable vibrant vice victim victory video view viewer village
    villain violate violation violence violent virtual virtually virtue virus visible
    vision visit visitor visual vital vitamin vivid vocal voice void volcano volume
    voluntary volunteer vote voter vow vowel voyage vulnerable
    wade wage wagon waist wait waiter wake walk wall wallet wander want war ward warm
    warmth warn warning warrant warrior wash waste watch water wave wax way weak weaken
    weakness wealth wealthy weapon wear weary weather weave web wedding wednesday weed
    week weekend weekly weep weigh weight weird welcome welfare well west western wet
    whale what whatever wheat wheel when whenever where whereas wherever whether which
    while whip whisper whistle white who whoever whole wholly whom whose why wicked
    wide widely widen widespread widow width wife wild wildly wildlife will willing
    willingly win wind window wine wing wink winner winter wipe wire wisdom wise wish
    wit witch with withdraw within without witness wolf woman women wonder wonderful
    wood wooden wool word work worker working workout works workshop world worm worn
    worry worse worship worst worth worthy would wound wrap wrath wreck wrench wrestle
    wrist write writer writing written wrong wrote
    yard yarn yawn yeah year yearly yell yellow yes yesterday yet yield you young
    youngster your yours yourself youth zebra zero zinc zone zoo
    """.split()
)

_DICTIONARY = Path("/usr/share/dict/words")
_common_words: set[str] | None = None


def _everyday_words() -> set[str]:
    global _common_words
    if _common_words is None:
        words = set(BUILTIN_EVERYDAY_WORDS)
        if _DICTIONARY.exists():
            lower, proper = set(), set()
            for w in _DICTIONARY.read_text(encoding="utf-8", errors="ignore").split():
                (proper if w[:1].isupper() else lower).add(w.lower())
            words |= (lower - proper)
        _common_words = words
    return _common_words


_NAME = r"([A-Z][a-z]+(?:-[A-Z][a-z]+)?)"
_LEAD = r"^(?:(?:and|so|okay|ok|right|great|good|thanks|thank you|alright|now|next|well|yes|no|sure|perfect)[,.!]?\s+)*"
RE_ADDRESS_START = re.compile(_LEAD + _NAME + r"\s*[,?!]", re.IGNORECASE)
RE_ADDRESS_END = re.compile(r",\s*" + _NAME + r"\s*[?.!]*$", re.IGNORECASE)
RE_SELF = [
    re.compile(r"\bmy name is\s+" + _NAME, re.IGNORECASE),
    re.compile(r"\b(?:i'm|i am)\s+" + _NAME, re.IGNORECASE),
    re.compile(r"\bthis is\s+" + _NAME + r"(?=\s*(?:,|\.|!|$|\s+(?:from|here|speaking|with|on)\b))", re.IGNORECASE),
    re.compile(r"(?:^|,\s*)" + _NAME + r"\s+here\b", re.IGNORECASE),
]
RE_THANKS = re.compile(r"^(?:thanks|thank you|cheers)[,!]?\s+" + _NAME + r"\b", re.IGNORECASE)
RE_COMMA_WORD = re.compile(r",\s*([A-Za-z]+)\b(?:\s+([A-Za-z']+))?")
RE_MID_CAPITAL = re.compile(r"(?<=[a-z,;]\s)([A-Z][a-z]+)\b")

ATTENDEE_MATCH = 0.75
ATTENDEE_STRICT = 0.80
_SOUND_RULES = (("ph", "f"), ("sh", "x"), ("ch", "x"), ("ck", "k"), ("c", "k"), ("q", "k"),
                ("g", "k"), ("v", "f"), ("z", "s"), ("w", ""))
THIRD_PERSON_NEXT = set(
    "is was has had said says will would did does can could should mentioned thinks thought "
    "and or who which that from also too as s's".split()
)
MENTION_BEFORE = set("with to about for from and or of by tell ask told asked like than cc ping at on in".split())
YOU_WITHIN = 7
BACKCHANNEL_WORDS = set(
    "okay ok cool sorry yeah yes yep yup sure right thanks thank you great good sounds nice perfect alright "
    "all uh um mm mhm hmm excellent there no oh fine got it bye see ya so well".split()
)


def sound_key(word: str) -> str:
    w = re.sub(r"[^a-z]", "", word.lower())
    for a, b in _SOUND_RULES:
        w = w.replace(a, b)
    return w[:1] + re.sub(r"[aeiouy]", "", w[1:])


def attendee_match(
    word: str | None, attendees: list[str] | tuple[str, ...], threshold: float = ATTENDEE_MATCH
) -> str | None:
    if not word or not attendees:
        return None
    w = word.lower()
    for name in attendees:
        if w == name.lower():
            return name
    if len(w) < 3 or w in NOT_NAMES:
        return None
    key = sound_key(w)
    score, best = max((SequenceMatcher(None, key, sound_key(n)).ratio(), n) for n in attendees)
    return best if score >= threshold else None


def _stems(w: str) -> set[str]:
    out = {w}
    for suffix, adds in (("ies", ("y",)), ("ing", ("", "e")), ("ed", ("", "e")), ("es", ("",)), ("s", ("",)), ("ly", ("",))):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            base = w[: -len(suffix)]
            out |= {base + a for a in adds}
            if len(base) > 3 and base[-1] == base[-2]:
                out.add(base[:-1])
    return out


def _is_name(
    word: str | None, known: frozenset[str] | set[str] = frozenset(), proper: frozenset[str] | set[str] = frozenset()
) -> bool:
    if not word or len(word) < 2 or not word[0].isupper():
        return False
    w = word.lower()
    if w in known:
        return True
    if w in NOT_NAMES:
        return False
    if len(w) >= MIN_DICTIONARY_CHECK and w not in proper and _stems(w) & _everyday_words():
        return False
    return True


def _plain_word(word: str) -> bool:
    return not (_stems(word.lower()) & _everyday_words()) and word.lower() not in NOT_NAMES


def _attendee_address(text: str, attendees: list[str] | tuple[str, ...]) -> str | None:
    for m in RE_COMMA_WORD.finditer(text):
        nxt = (m.group(2) or "").lower()
        name = attendee_match(m.group(1), attendees)
        if name and nxt not in THIRD_PERSON_NEXT:
            return name
    words = re.findall(r"[A-Za-z']+", text)
    for i, word in enumerate(words):
        if not _plain_word(word) or (i and words[i - 1].lower() in MENTION_BEFORE):
            continue
        name = attendee_match(word, attendees, ATTENDEE_STRICT)
        if name and any(w.lower() in ("you", "your") for w in words[i + 1 : i + 1 + YOU_WITHIN]):
            return name
    return None


def extract_cues(
    text: str,
    known: frozenset[str] | set[str] = frozenset(),
    proper: frozenset[str] | set[str] = frozenset(),
    attendees: list[str] | tuple[str, ...] = (),
) -> list[tuple[str, str]]:
    text = text.strip()

    def name_of(word: str | None) -> str | None:
        if not word or word.lower() in {"thanks", "thank"}:
            return None
        return attendee_match(word, attendees) or (word if _is_name(word, known, proper) else None)

    cues: list[tuple[str, str]] = []
    for pattern in RE_SELF:
        for m in pattern.finditer(text):
            name = name_of(m.group(1))
            if name and ("self", name) not in cues:
                cues.append(("self", name))
    m = RE_THANKS.match(text)
    if m and name_of(m.group(1)):
        cues.append(("thanks", name_of(m.group(1))))
    elif not cues:
        m = RE_ADDRESS_START.match(text) or RE_ADDRESS_END.search(text)
        name = name_of(m.group(1)) if m else None
        if not name and attendees:
            name = _attendee_address(text, attendees)
        if name:
            cues.append(("address", name))
    return cues


def is_backchannel(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return not words or all(w in BACKCHANNEL_WORDS for w in words)


def proper_nouns(text: str) -> set[str]:
    return {w.lower() for w in RE_MID_CAPITAL.findall(text)}


@dataclass
class Voice:
    id: str
    total: np.ndarray
    seconds: float = 0.0
    sentences: int = 0

    @property
    def centroid(self) -> np.ndarray:
        return self.total / (np.linalg.norm(self.total) + 1e-9)

    def add(self, emb: np.ndarray, seconds: float) -> None:
        self.total = self.total + emb * min(seconds, 10.0)
        self.seconds += seconds
        self.sentences += 1


@dataclass
class Handoff:
    name: str
    by: str
    waited: int = 0


@dataclass
class SpeakerTracker:
    """Thread-safe voice clustering + conversational cue naming for one meeting."""

    cfg: SpeakersCfg
    user_names: list[str]
    voice_model: VoiceModel | None = None
    tuning: VoiceTuning = field(default_factory=VoiceTuning)
    voiceprints: dict[str, np.ndarray] = field(default_factory=dict)
    sample_rate: int = 16000
    on_change: Callable[[dict[str, str]], None] = lambda _names: None

    def __post_init__(self) -> None:
        if self.voice_model is not None and hasattr(self.voice_model, "tuning"):
            self.tuning = self.voice_model.tuning
        self.threshold = self.cfg.threshold if self.cfg.threshold is not None else self.tuning.threshold
        self.voices: dict[str, Voice] = {}
        self.names: dict[str, str] = {}
        self.manual: dict[str, str] = {}
        self.attendees: list[str] = []
        self.history: list[tuple[str, str, str | None]] = []
        self.last: str = ""
        self._prev_turn: str = ""
        self._cue_ev: dict[str, dict[str, float]] = {}
        self._print_ev: dict[str, dict[str, float]] = {}
        self._handoff: Handoff | None = None
        self._aliases = {n.lower(): (self.user_names[0] if self.user_names else n) for n in self.user_names}
        self._merged: dict[str, str] = {}
        self._relabel = False
        self.known: set[str] = {n.lower() for n in self.user_names} | {n.lower() for n in self.cfg.people}
        self.proper: set[str] = set()
        self._lock = threading.RLock()
        self._embed_lock = threading.Lock()
        self._changed: dict[str, str] | None = None

    def set_user_names(self, names: list[str]) -> None:
        with self._lock:
            self.user_names = list(names)
            self._aliases = {n.lower(): names[0] for n in names}
            self.known |= {n.lower() for n in names}
            self._replay()
        self._notify()

    @property
    def user(self) -> str:
        return self.user_names[0] if self.user_names else ""

    @property
    def evidence(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for store in (self._cue_ev, self._print_ev):
            for vid, ev in store.items():
                row = out.setdefault(vid, {})
                for name, w in ev.items():
                    row[name] = row.get(name, 0.0) + w
        return out

    def set_attendees(self, names: list[str]) -> None:
        with self._lock:
            self.attendees = [n.strip() for n in names if n.strip()]
            self.known |= {n.lower() for n in self.attendees}
            self._replay()
        self._notify()

    def set_name(self, voice_id: str, name: str) -> None:
        with self._lock:
            vid = self.resolve(voice_id)
            name = self._canon(name.strip()) if name.strip() else ""
            for other, n in list(self.manual.items()):
                if n == name:
                    del self.manual[other]
            if name:
                self.manual[vid] = name
            else:
                self.manual.pop(vid, None)
            self._relabel = True
            self._resolve_names()
        self._notify()

    def counts(self) -> tuple[int, int]:
        with self._lock:
            return len(self.voices), sum(1 for v in self.voices if v in self.names)

    def voice_summary(self) -> list[tuple[str, str, int, str]]:
        counts: dict[str, int] = {}
        latest: dict[str, str] = {}
        with self._lock:
            for vid, text, _ in self.history:
                vid = self.resolve(vid)
                counts[vid] = counts.get(vid, 0) + 1
                latest[vid] = text
            return sorted(
                ((v, self.display(v), counts.get(v, 0), latest.get(v, "")) for v in self.voices),
                key=lambda r: -r[2],
            )

    @classmethod
    def from_meeting(cls, cfg: SpeakersCfg, user_names: list[str], segments: list, saved: dict | None) -> "SpeakerTracker":
        t = cls(cfg, user_names)
        saved = saved or {}
        t._merged = dict(saved.get("_merged", {}))
        for seg in segments:
            vid = t.resolve(getattr(seg, "speaker", ""))
            if vid and vid not in t.voices:
                t.voices[vid] = Voice(vid, np.zeros(1))
            if vid:
                t.history.append((vid, seg.text, getattr(seg, "source", "") or None))
        for vid, info in saved.items():
            if not vid.startswith("_") and isinstance(info, dict) and info.get("manual"):
                t.manual[vid] = info.get("name", "")
        t.attendees = list(saved.get("_attendees", []))
        t.known |= {n.lower() for n in t.attendees}
        t._replay()
        t._changed = None
        return t

    def resolve(self, voice_id: str) -> str:
        with self._lock:
            while voice_id in self._merged:
                voice_id = self._merged[voice_id]
            return voice_id

    def display(self, voice_id: str) -> str:
        if not voice_id:
            return ""
        with self._lock:
            vid = self.resolve(voice_id)
            if vid in self.names:
                return self.names[vid]
            if vid in self.voices:
                return f"Speaker {vid[1:]}"
            return voice_id

    def assign(self, audio: np.ndarray | None, text: str, source: str | None = None) -> str:
        seconds = 0.0 if audio is None else len(audio) / self.sample_rate
        emb = None
        if self.voice_model is not None and seconds >= self.tuning.min_embed_seconds:
            with self._embed_lock:
                emb = self.voice_model.embed(audio)
        with self._lock:
            vid = self._cluster(emb, seconds)
            if vid:
                self.history.append((vid, text, source))
                self._apply_sentence(vid, text, source, prev=self._prev_turn)
                self._merge_similar()
                vid = self.resolve(vid)
                self.last = vid
                if not is_backchannel(text):
                    self._prev_turn = vid
                self._resolve_names()
        self._notify()
        return vid

    def snapshot(self) -> dict:
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> dict:
        evidence = self.evidence
        return {
            vid: {
                "name": self.names.get(vid, ""),
                "manual": vid in self.manual,
                "seconds": round(v.seconds, 1),
                "sentences": v.sentences,
                "evidence": {k: round(s, 1) for k, s in sorted(evidence.get(vid, {}).items(), key=lambda kv: -kv[1])},
            }
            for vid, v in self.voices.items()
        } | {"_merged": dict(self._merged), "_attendees": list(self.attendees)}

    def named_prints(self, min_seconds: float = 10.0) -> dict[str, np.ndarray]:
        out = {}
        with self._lock:
            evidence = self.evidence
            for vid, name in self.names.items():
                v = self.voices[vid]
                sure = vid in self.manual or evidence.get(vid, {}).get(name, 0) >= MIN_SCORE
                if v.seconds >= min_seconds and sure:
                    out[name] = v.centroid
        return out

    def _cluster(self, emb: np.ndarray | None, seconds: float) -> str:
        if emb is None:
            return self.last
        scored = sorted(((float(v.centroid @ emb), vid) for vid, v in self.voices.items()), reverse=True)
        best_sim, best = scored[0] if scored else (-1.0, "")
        runner_up = scored[1][0] if len(scored) > 1 else -1.0
        if best and best_sim >= self.threshold:
            vid = best
        elif seconds >= self.tuning.found_seconds:
            vid = f"S{len(self.voices) + 1}"
            self.voices[vid] = Voice(vid, np.zeros_like(emb))
            self._check_prints(vid, emb)
        elif best and best_sim - runner_up >= self.tuning.short_margin:
            vid = best
        else:
            return self.last
        if seconds >= self.tuning.found_seconds or self.voices[vid].sentences == 0:
            self.voices[vid].add(emb, seconds)
        return vid

    def _merge_similar(self) -> None:
        ids = list(self.voices)
        for i, a in enumerate(ids):
            for b in ids[i + 1 :]:
                if a in self.voices and b in self.voices:
                    if float(self.voices[a].centroid @ self.voices[b].centroid) >= self.tuning.merge_similarity:
                        self._fold(b, into=a)

    def _fold(self, src: str, into: str) -> None:
        s, d = self.voices.pop(src), self.voices[into]
        d.total, d.seconds, d.sentences = d.total + s.total, d.seconds + s.seconds, d.sentences + s.sentences
        for store in (self._cue_ev, self._print_ev):
            for name, w in store.pop(src, {}).items():
                self._add(store, into, name, w)
        if src in self.manual and into not in self.manual:
            self.manual[into] = self.manual[src]
        self.manual.pop(src, None)
        self._merged[src] = into
        self._relabel = True
        if self.last == src:
            self.last = into
        if self._handoff and self._handoff.by == src:
            self._handoff.by = into

    def _check_prints(self, vid: str, emb: np.ndarray) -> None:
        for name, vp in self.voiceprints.items():
            if float(vp @ emb) >= self.tuning.print_match:
                self._add(self._print_ev, vid, name, W_PRINT)

    def _canon(self, name: str) -> str:
        return self._aliases.get(name.lower(), name[:1].upper() + name[1:])

    def _add(self, store: dict[str, dict[str, float]], vid: str, name: str, weight: float) -> None:
        name = self._canon(name)
        ev = store.setdefault(vid, {})
        ev[name] = ev.get(name, 0.0) + weight

    def _apply_sentence(self, vid: str, text: str, source: str | None, prev: str) -> None:
        self._apply_cues(vid, text, prev)
        if source in ("me", "others") and self.user:
            self._add(self._cue_ev, vid, self.user, W_SOURCE if source == "me" else -W_SOURCE)

    def _replay(self) -> None:
        self._cue_ev, self._handoff = {}, None
        prev = ""
        for vid, text, source in self.history:
            vid = self.resolve(vid)
            self._apply_sentence(vid, text, source, prev)
            if not is_backchannel(text):
                prev = vid
        self._relabel = True
        self._resolve_names()

    def _apply_cues(self, vid: str, text: str, prev: str) -> None:
        if self._handoff and not is_backchannel(text):
            if vid != self.resolve(self._handoff.by):
                self._add(self._cue_ev, vid, self._handoff.name, W_ADDRESS)
                self._handoff = None
            else:
                self._handoff.waited += 1
                if self._handoff.waited > HANDOFF_MAX_SEGMENTS:
                    self._handoff = None
        self.proper |= proper_nouns(text)
        people = self.attendees or self.user_names[:1]
        for kind, name in extract_cues(text, self.known, self.proper, people):
            if kind == "self":
                self._add(self._cue_ev, vid, name, W_SELF)
            elif kind == "address":
                self._add(self._cue_ev, vid, name, W_NOT)
                self._handoff = Handoff(self._canon(name), by=vid)
            elif kind == "thanks":
                self._add(self._cue_ev, vid, name, W_NOT)
                if prev and prev != vid:
                    self._add(self._cue_ev, prev, name, W_THANKS)

    def _resolve_names(self) -> None:
        names: dict[str, str] = {}
        taken: set[str] = set()
        for vid, name in self.manual.items():
            if vid in self.voices and name:
                names[vid] = name
                taken.add(name)
        pairs = sorted(
            ((score, vid, name) for vid, ev in self.evidence.items() if vid in self.voices for name, score in ev.items()),
            reverse=True,
        )
        for score, vid, name in pairs:
            if score < MIN_SCORE:
                break
            if vid not in names and name not in taken:
                names[vid] = name
                taken.add(name)
        if names != self.names or self._relabel:
            self.names = names
            self._relabel = False
            self._changed = dict(names)

    def _notify(self) -> None:
        with self._lock:
            changed, self._changed = self._changed, None
        if changed is not None:
            self.on_change(changed)


def load_namer(meeting_dir: Path) -> Callable[[str], str]:
    f = meeting_dir / "speakers.json"
    if not f.exists():
        return lambda speaker: speaker
    data = json.loads(f.read_text(encoding="utf-8"))
    merged = data.get("_merged", {})

    def namer(speaker: str) -> str:
        while speaker in merged:
            speaker = merged[speaker]
        info = data.get(speaker)
        if isinstance(info, dict):
            return info.get("name") or f"Speaker {speaker[1:]}"
        return speaker

    return namer


def voices_dir(meetings_dir: Path, model_id: str = "titanet") -> Path:
    base = meetings_dir / "_voices"
    return base if model_id == "titanet" else base / model_id


def voice_file(meetings_dir: Path, name: str, model_id: str = "titanet") -> Path:
    return voices_dir(meetings_dir, model_id) / f"{quote(name, safe='')}.npy"


def load_voiceprints(
    meetings_dir: Path, names: list[str] | None = None, model_id: str = "titanet"
) -> dict[str, np.ndarray]:
    d = voices_dir(meetings_dir, model_id)
    if not d.exists():
        return {}
    out = {}
    for f in d.glob("*.npy"):
        name = unquote(f.stem)
        if names is None or name in names:
            v = np.load(f)
            out[name] = v / (np.linalg.norm(v) + 1e-9)
    return out


def save_voiceprint(
    meetings_dir: Path, name: str, emb: np.ndarray, blend: float = 0.3, model_id: str = "titanet"
) -> Path:
    path = voice_file(meetings_dir, name, model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    emb = emb / (np.linalg.norm(emb) + 1e-9)
    if path.exists():
        old = np.load(path)
        emb = (1 - blend) * old / (np.linalg.norm(old) + 1e-9) + blend * emb
        emb = emb / (np.linalg.norm(emb) + 1e-9)
    np.save(path, emb.astype(np.float32))
    return path
