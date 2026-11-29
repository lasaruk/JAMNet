# Purpose

JAMNet is a MIDI controller to accompany a free playing pianist with automatically created drum, bass, rhythm, and background tracks for various musical styles.

This document summarizes the requirements.

Requirements begin with "object shall". Any statement, which is not written in this language, is a comment. Comments are used to explain the requirements.

# Preliminaries

JAMNet is a machine learning software. 

JAMNet contains a C++ application and a set of training scripts. They will be consistently referred to as the application and the training.

## Inference 

During inference the user simply starts the application, selects the device and plays. The rest shall be accomplished by the user interface.

There are a minor set of controls, which help the user to override the behavior of the network, called a desire. However, these controls are not meant to be used constantly as a control mechanism known from entertainer keyboards. They are more settings and means to overcome unwanted behavior of the application.

## Training

JAMNet uses a unified event-based representation of music.

All musical events, regardless of their origin or instrument, are stored in a single chronologically ordered event sequence.

Every event shall have:

- A global timestamp relative to the beginning of the recording.
- A part identifier specifying the musical source of the event.
- An event type.
- Event-specific attributes.

The part identifier distinguishes the human piano performance from the individual accompaniment instruments. All parts share the same global time reference. Consequently, synchronization between parts is inherent in the event representation.

The event timestamp defines the temporal position of an event. During training and inference, events are interpreted relative to the current reference time. Events before that time represent musical history; events after that time represent future events or prediction targets.

The distinction between input and target data is determined by the event's part and temporal position, not by separate recordings or files.

The event sequence is the common data representation used for recording, playback, training and inference.

# Interface

The application shall from a single MIDI device take MIDI events as inputs and publish MIDI events as outputs.

The application shall scan available devices and enable the user to select one of the devices as a source.

The application shall use the MIDI events of a single channel as input. The channel is the channel on which the human player plays manually.

The application shall enable the user to select the input channel.

The application shall display the events played by the human player on a piano roll. 

The application shall display the events played by the accompaniment on the piano roll.

The application shall display the following items in addition:

- The genre of the music, e.g. JAZZ, POP, FUNK, LATIN etc.
- The groove, e.g. STRAIGHT, SWING, SHUFFLE
- The current signature (3/4, 4/4 etc.)
- The current position of the beat in the bar
- The current speed of play in Beats Per Minute (BPM)
- The current chord with extensions
- The next chord with extensions and the number of beats and time until it will be played
- The current variation including SILENCE, INTRO, ENDING, VERSE, CHORUS, BRIDGE, FILL, BREAK
- The current intensity variation including SILENCE, SOFT, MODERATE, HARD
- The current pattern, e.g. (II_V_I_Major)
- The current position in the pattern
- Confidence of the recognition

The variations represent styles on an entertainment keyboard. They are part of the desire. Same applies to the genre variation, speed, chord, and the signature.

Notice that all rhythmic patterns can contain fills or breaks. A FILL variation corresponds to a typically one bar long phrase of music with the specific function to transit from one other part to the next. It is a convenience to express the transition. For example a typical sequence can be VERSE, FILL, CHORUS, or VERSE with SOFT density followed by a FILL followed by a VERSE with MODERATE density.

The application shall enable the user to override the accompaniment by pressing one of the following buttons:

- Start: Shall start immediately without user playing anything.
- Stop: Shall start the ending variation and goes to SILENCE even if the human player is playing
- Fill: Shall initiate a fill
- Break: Shall play a break for one bar

The above time controls enable the user to perform specific songs requiring a start before the user plays anything or ending the song intermediately.

The application shall enable user to manually set the style, variation, bar variation, chord, chord function in the music as a desire and visually tell the user, which part is set as desire (and which is automatically detected).

The application shall enable the user to adjust the volume of each separate instrument in the accompaniment and the sum of all instruments in the accompaniment.

The application shall enable the user to input the instrument type. This can happen by listening by listening to instrument change events on the MIDI channel.

The application shall enable the user to input the device type. This can happen by automatically interpreting the device message.

The application shall take an pre-compiled ONNX network module file as input and use it to generate the output events.

The application shall be able to record all tracks.

The application shall be able to play back all tracks.

The application shall be able to save and load tracks, tunes, or training sets as events. See the training section for the format specification.

The application shall not store events with INVALID type and ignore events with any type other than specified on reading.

# Functional requirements

The application shall be silent if no user inputs have been provided in the entire time horizon. This defines also the stopping behavior.

The application shall constantly listen for the user inputs.

The application shall always accompaniment when the human user is playing.

Note that silence or a rhythmic drum part is equally feasible way of accompaniment as any other music.

If the desire is set to stop, the accompaniment shall transition to ENDING and eventually go to SILENCE on all parts after [MAX_CONTINUE_BARS](2) bars.

The application shall automatically detect the style, variation, bar variation, chord, chord function in the music, and play the respective accompaniment pattern.

The application shall preferably override the style, variation, bar variation, chord, chord function in the music, and play the respective accompaniment pattern if the respective desire is set.

The application shall continue playing if the human player does not provide input for a fixed user-specified number of bars and then transit to ending variation.

The application shall automatically add fills, breaks, accents, and solos, where it feels them to be necessary.

The application shall not try to override the users input such that the music sounds obviously dissonant. Instead, if the user plays notes dissonant to the accompaniment, the dissonant parts shall softly fade and adapt to users inputs. This is specifically important for bass. Example: If the user plays a walking bass in the left, the accompaniment shall try to imitate it with tha bass part, not play a contradictive pattern. If it is not possible, the bass shall go silent. Same is true for automatically generated solos.

The application shall play the predicted events if they are closer than [MAX_PLAY_THRESHOLD](0.01) seconds in the future.

The application shall constantly check the next predicted event.

The application shall keep track of already pressed or played events and ignore multiple NOTE_ON events in case the specific note is already played or if the time difference between the on and off events is smaller than [MAX_PLAY_THRESHOLD].

The application shall disregard ignored events for auto-regression.

The application shall automatically play note-off events for notes which have passed their predicted duration interval.

# Architecture

The application shall have a MIDI controller module, which connects to the MIDI subsystem and listens in a thread to MIDI events and publishes new MIDI events on request.

The application shall have a machine learning block, which loads and executes a pre-compiled ONNX file in a thread.

The application shall have a GUI, which contains all other modules and provides a user interface.

## Network architecture

The network shall implement a time-based transformer.

The network shall memorize all its outputs and put at most [MAX_INPUT_EVENTS](100) most recent valid outputs and user inputs in the input.

The events marked INVALID shall be ignored during the auto-regression.

An event slot shall be marked INVALID if the soft-max event-type output is INVALID as the highest-probability event type.

An INVALID event slot shall not be published, scheduled, or added to the auto-regressive input cache.

In case that the user inputs are conflicting with the events produced by the network, the user inputs shall be given priority.

The input MIDI events are encoded as tokens, one token per event.

Each token has the following trained attributes:

- Part of the event, which is one of HUMAN, DRUMS, BASS, PAD, RHYTHM
- Relative time to the current timer in seconds
- Event type, which is one of INVALID, NOTE_ON, NOTE_OFF, CHORD, BEAT, VARIATION
- Pitch of the note as a number between [MIN_PITCH](21) and [MAX_PITCH](108)
- Velocity of the note as a number between 0 and 127
- Duration is a number between 0 and [MAX_DURATION](10) sec
- Phrase, which is a [MAX_PHRASE_LENGTH](5) sequence of a (DEGREE, MODIFIER, ROLE), where DEGREE is one of the 0, 1, 2, ..., 7, MODIFIER is one of the STRAIGHT, FLAT, SHARP, and ROLE is one of the NOTHING, SUBSTITUTION, PASSING. The DEGREE of zero marks an unknown phrase.
- Chord, which is a sequence of DEGREE, MODIFIER, QUALIFIER, EXT1, MODIFIER, EXT2, MODIFIER where DEGREE is one of the 0, 1, 2, ... 7, QUALIFIER is one of the MINOR, MAJOR, SUSPENDED, DOMINANT, DIMINISHED and EXT1 and EXT2 are one of the ADD9, ADD11, ADD13 and the MODIFIER is one of the STRAIGHT, FLAT, SHARP.
- Position is a number between 1 and [MAX_PHRASE_LENGTH]
- Signature, which is one of the 2/4, 3/4, 4/4, 6/8, and 5/4
- Beat, which is one of the 1, ..., 6
- BPM, which is a number between -1 and 1 linearly representing -1 = [MIN_BPM](40) and 1 = [MAX_BPM](260)
- Variation, which is one of the SILENCE, INTRO, ENDING, VERSE, CHORUS, BRIDGE, FILL, BREAK
- Intensity of the variation, which is SILENCE, SOFT, MODERATE, HARD

## Encodings

The time shall be encoded as a number between -1 and 1, -1 meaning infinite in the past, zero meaning current time, and 1 meaning future.

The velocity shall be encoded as a number between -1 and 1, -1 meaning silent, 1 meaning maximum loudness.

The time shall be encoded as an extra input, not as positional encoding, since the time is essential for the music application.

Each encoded token shall pass through the transformer in the order of relative time.

The part, event type, and pitch inputs shall first be represented as one-hot vectors.

The pitch input shall use a one-hot vector of dimension [MAX_PITCH_DIMENSION](88). The vector [1, 0, ...] shall correspond to pitch [MIN_PITCH]. The vector [0, ..., 1] shall correspond to pitch [MAX_PITCH].

Pitches which are outside of the range of a piano keyboard shall be ignored in the input. During inference the MIDI controller shall not propagate such events to the network. During training the data loader shall not create events/tokens.

All tokens shall share learned MLP encoders that transform these vectors into dense vectors. 

The pitch encoder shall produce a learned pitch embedding with [PITCH_EMBEDDING_SIZE](32) values.

Non-note events and INVALID events shall use an all-zero pitch vector marking an empty pitch.

The duration shall be linearly normalized from 0 to [MAX_DURATION] seconds to -1 to 1.

For a NOTE_ON event, the duration shall specify the maximum lifetime until an automatic NOTE_OFF event is triggered.

For a NOTE_OFF event, the duration shall specify the maximum interval until a further NOTE_ON event may be triggered.

The BPM shall be linearly normalized from [MIN_BPM] to [MAX_BPM] BPM to -1 to 1.

The transformer shall return a latent feature vector, which is processed by multiple heads. The feature vector shall be obtained by an MLP combined with pooling applied to the output of the transformer block.

There shall be separate instrument heads for drums, bass, pad, and rhythm. This distinction allows adding or removing heads in the future without changing the entire architecture.

Each instrument head shall return exactly [MAX_OUTPUT_EVENTS](10) tokens as output.

The tokens shall be ordered by their predicted relative time.

The application shall publish valid tokens and schedule published tokens in the input cache.

A new inference call shall occur for each human MIDI event or after [MAX_PREDICTION_DELAY](50) milliseconds.

## Desire 

The desire shall contain the following entries

- Genre, which is one of the JAZZ, POP, FUNK, LATIN
- Style, which is one of the STRAIGHT, SWING, SHUFFLE
- Signature, which is one of the 2/4, 3/4, 4/4, 6/8, and 5/4
- BPM, which is a number between -1 and 1 linearly representing -1 = [MIN_BPM] and 1 = [MAX_BPM]
- Variation, which is one of the SILENCE, INTRO, ENDING, VERSE, CHORUS, BRIDGE, FILL, BREAK
- Intensity of the variation, which is SILENCE, SOFT, MODERATE, HARD

It shall contain an empty state for every categorical and numerical entry.

The desire shall be encoded as a fixed-width vector separate from the event sequence.

The desired-value vector shall be projected by an MLP and added to the pooled transformer latent feature vector before the instrument heads.

A manual desire shall replace the corresponding automatically detected value.

An empty manual desire shall select the corresponding automatically detected value.

## Network layout

The transformer network shall have the following layout

- 4 transformer encoder layers,
- 256-dimensional hidden state,
- 8 attention heads,
- 1024-dimensional MLP layer,
- [MAX_INPUT_EVENTS] maximum input events,
- Four separate output heads,
- [MAX_OUTPUT_EVENTS] output slots per instrument.

# Non-functional requirements

## Compatibility

The application shall recognize the following keyboards:

- Roland FP-Family, specifically FP-90
- Korg PaX-Family, specifically Korg PaX5

## Runtime

The core of the application shall run in real time and provide the output in less than [MAX_LATENCY](10) milliseconds on a Mac M1 using full hardware acceleration, if necessary.

The core of the application defines part which is triggered when a new MIDI event arrives, until the output is processed and a new MIDI events are published. 

Multiple MIDI events may be accumulated over a time [MAX_MIDI_LATENCY](2) milliseconds. 

## Python

Python code shall be placed in files with capital case notation.

There shall be exactly one file per class.

Supporting functions may be defined out of class in the same file, if needed by other modules.

Each function shall be commented in the triple quote style.

The function description shall be placed as the first item in the comment.

The description shall be at least one sentence but can be longer if required.

The function parameters and return values shall be commented simply by writing the name followed by a colon and the description. For example "x : Position of the note".

Each non-trivial block of code shall be commented.

The comments of code shall always precede the line and shall not contain code.

There shall not be comments behind any line.

There shall not be unnecessary code ornamentation or decorative comments.

# Training

The human performance is the primary input to the network.

The accompaniment parts (drums, bass, pad and rhythm) are the prediction targets.

All constants defined by this document shall take default values. The default values are specified at the first use of the constant in brackets.

## Data specification

The training set shall be split in folders according to the genre. The folders name shall exactly match the genre name used as a label for training. 

For example, on top level, folders like "jazz", "pop", etc. are available.

Each genre shall contain folders containing one specific genre variation.

For example, on the level of "jazz", you can find variations like "bebop" or "swing". They resemble style variations which a experienced user expects on an entertainer keyboard.

Each genre variation folder shall contain JSON files containing training data for each specific instance.

Each JSON file shall be a dictionary with the following fields

- "name" : Name of the tune,
- "genre" : Genre of the tune,
- "groove": Groove variation of the genre,
- "tracks" : List of tracks.

Each track in the JSON shall be a dictionary with the following fields

- "name" : Name of the track
- "part" : Part of the event, which is one of  "all", "human", "drums", "bass", "pad", "rhythm"
- "instrument" : Type of the instrument playing the part
- "volume" : Volume at which the instrument shall be played
- "events" : List of synchronized events of the full recording in the order of time.

The events in the .json shall be dictionaries with the shared keys

- "time" : Global time since the start of the recording,
- "type" : Event type, which is one of "on", "off", "chord", "beat", "variation".

Notice that the type cannot be "invalid", as all events in the ground truth data are valid per construction. 

Note events with type "on" and "off" shall have additional fields

- "pitch" : Pitch of the note as a number between [MIN_PITCH] and [MAX_PITCH]
- "velocity" : Velocity of the note as a number between 0 and 127
- "duration" : Predicted duration of the event, in case of a "on" event it is the maximum duration until an automatic note-off event is triggered, in case of a "off" event, it is the maximum duration in which no further note on event shall be played.

Events with non-note type only define structure in the predicted music played by the network. They support playing but have no influence on the actual music produced by the software.

Events of type "chord" shall have part "all" and have additional fields

- "phrase" : Phrase written as a sequence of roles separated by "_" and a suffix with additional qualifier, or "unknown"
- "chord" : Chord with extensions in the standard music notation, e.g. "Emin7b5add9". The extensions shall be written in the increasing order.
- "position": Position inside the phrase as a number between the phrase parts or zero

The "phrase" field defines a fixed size sequence of chord functions. 

The possible functions shall be

- "I", "II", the main positions in the respective diatonic scale,
- Modifiers like "b" and "#",
- Substitutions for other chords marked by "s".

A typical phrase is for example "II-Vs-I" meaning that it is a II-V-I with V being substituted by another chord, for example by a tritone. The actual type of the chord is written in the field "chord" of the same message.

Events of type "beat" shall have part "all" and the fields

- "bar" : Number of the bar from the start of the recording,
- "bpm" : Beats per minute. This implicitly defines the time to the next bar or beat,
- "signature" : Written out as N over M separated by a slash, e.g. "3/4",
- "beat" : Number between 1 and N.

Events of type "variation" shall have part "all" and the fields

- "variation": Variation written out including "silence", "intro", "ending", "verse", "chorus", "bridge", "fill"
- "intensity": Intensity of the variation "silence", "soft", "moderate", "hard"

The training shall contain variations for musical phrases and tunes. The variations are named exactly according to their variation name used for training with the suffix "_phrase". The tunes are named by name with the suffix "_tune".

All data sets shall contain 5 parts including human play, drums, bass, pad, and rhythm.

If the current time interval does not contain data from a part the part shall be considered silent in the past. No special treatment is required. It is expected that the part then does not produce outputs in the future as well and the events are INVALID.

The musical phrases contain variations of phrases important for the genre. The tunes contain complete songs from beginning to the end or their parts.

## Training procedure

The training shall occur in batches of training samples of predefined length [BATCH_LENGTH](4). Each sample is a moment in time of a single recording.

For a global time t_curr of the sample each sample with the global time t_samp shall be marked with a relative time t = t_samp - t_curr. 

The time shall be encoded by t_enc = tanh([TIME_STRETCH]*t) to [-1, 1], where [TIME_STRETCH](1.0) is a unit-less hyper-parameter defining the sensitivity of the network to past events.

The times for the samples shall be recomputed during training and inference for all events.

The model shall receive in a sample all events of all parts from a specified number of seconds [MAX_INPUT_TIME](10) but not more than [MAX_INPUT_EVENTS] in the past including the events played by the accompaniment as input in a sample.

The duration of a note for note-on and -off events shall be computed by the data loader. The duration for note-on events is clear by definition. For note off events it is the distance to the next note-on event on the same channel with the same pitch.

The model shall receive in a sample the desire containing the genre, genre variation, speed, chord, and the additional input like start, stop, etc. All of the inputs shall have a state "empty", which makes them irrelevant as input.

The model shall predict maximum [MAX_OUTPUT_EVENTS](10) events for each part from a specified maximum number of seconds [MAX_OUTPUT_TIME](2) into the future.

The model shall not receive future events or future accompaniment target events as input.

The target events for each instrument shall be sorted by relative time.

The earliest [MAX_OUTPUT_EVENTS] target events shall be assigned to the slots numbered from zero through [MAX_OUTPUT_EVENTS] minus one.

If an instrument has fewer than [MAX_OUTPUT_EVENTS] target events, each remaining slot shall be assigned INVALID.

If an instrument has more than [MAX_OUTPUT_EVENTS] target events, only the earliest [MAX_OUTPUT_EVENTS] target events shall be used.

Each sample shall be up- or down-scaled by a maximum specified number [MAX_SCALE_VARIATION](4) of semitones. The actual scale shall be noted in the sample.

Each sample shall be slowed down or speeded up by a maximum specified number [MAX_SPEED_VARIATION](20) of BPMs. The actual number of BPMs shall be noted in the sample.

Each sample shall contain a pause of the human input for a number of bars, which are selected randomly with Laplace probability of [PAUSE_PROBABILITY](0.01) on each bar separately.

The pauses shall only be applied to the human part.

The network shall use Huber soft L1 loss for all numerical outputs. The encoding of the outputs defines how the network shall output the values.

The network shall use the soft-max loss for categorical outputs, including the pitch.

The INVALID loss weight shall be [LOSS_INVALID](1.0).

The event-type loss weight shall be [LOSS_EVENT_TYPE](1.0).

The pitch loss weight shall be [LOSS_PITCH](2.0).

The relative-time loss weight shall be [LOSS_TIME](2.0).

The velocity loss weight shall be [LOSS_VELOCITY](1.0).

The duration loss weight shall be [LOSS_DURATION](1.0).

The structural categorical loss weight shall be [LOSS_STRUCTURAL](0.5).

During the training the data shall be split into [VALIDATION_SPLIT](15%) of validation data, which is persistent over the epochs.

## Training metrics

The training shall display the following metrics per epoch while running

- Current total loss
- Current validation loss
- Maximum loss per category of the output attribute, for example maximum pitch loss

The training shall save the best checkpoint per epoch during the training.

On start the training script shall verify if there is already a stored checkpoint.

The training shall reuse the checkpoint for initialization.

If the checkpoint contains diverging architecture the checkpoint shall not be abandoned. Instead the weights stemming from unchanged architecture parts shall be reused. All others shall be reinitialized.
