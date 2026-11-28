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

- The genre of the music, e.g. JAZZ, POP, FUNK, SAMBA etc.
- The genre variation, e.g. BALLAD, SLOW, FAST, STRAIGHT, GROOVE, SWING, SHUFFLE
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

# Functional requirements

The application shall be silent if no user inputs have been provided in the entire time horizon. This defines also the stopping behavior.

The application shall constantly listen for the user inputs.

The application shall always accompaniment when the human user is playing.

Note that silence or a rhythmic drum part is equally feasible way of accompaniment as any other music.

If the desire is set to stop, the accompaniment shall transition to ENDING and eventually go to SILENCE on all parts after [MAX_CONTINUE_BARS] bars.

The application shall automatically detect the style, variation, bar variation, chord, chord function in the music, and play the respective accompaniment pattern.

The application shall preferably override the style, variation, bar variation, chord, chord function in the music, and play the respective accompaniment pattern if the respective desire is set.

The application shall continue playing if the human player does not provide input for a fixed user-specified number of bars and then transit to ending variation.

The application shall automatically add fills, breaks, accents, and solos, where it feels them to be necessary.

The application shall not try to override the users input such that the music sounds obviously dissonant. Instead, if the user plays notes dissonant to the accompaniment, the dissonant parts shall softly fade and adapt to users inputs. This is specifically important for bass. Example: If the user plays a walking bass in the left, the accompaniment shall try to imitate it with tha bass part, not play a contradictive pattern. If it is not possible, the bass shall go silent. Same is true for automatically generated solos.

# Architecture

The application shall have a MIDI controller module, which connects to the MIDI subsystem and listens in a thread to MIDI events and publishes new MIDI events on request.

The application shall have a machine learning block, which loads and executes a pre-compiled ONNX file in a thread.

The application shall have a GUI, which contains all other modules and provides a user interface.

## Network architecture

The network shall implement a time-based transformer.

The input MIDI events are encoded as tokens, one token per event.

Each token has the following attributes:

- Part of the event, which is one of HUMAN, DRUMS, BASS, PAD, RHYTHM
- Relative time to the current timer in milliseconds
- Event type, which is one of NOTE_ON, NOTE_OFF, CHORD, BEAT, VARIATION
- Pitch of the note as a number between 0 and 128
- Velocity of the note as a number between 0 and 128

Each token shall pass an encoder, which is implemented as MLP.

The part, type, and pitch shall be encoded as one hot.

The time shall be encoded as a number between -1 and 1, -1 meaning infinite in the past, zero meaning current time, and 1 meaning future.

The velocity shall be encoded as a number between -1 and 1, -1 meaning silent, 1 meaning maximum loudness.

The time shall be encoded as an extra input, not as positional encoding, since the time is essential for the music application.

Each encoded token shall the transformer in the order of relative time.

The transformer shall return a latent feature vector, which is processed by multiple heads. The feature vector shall be obtained by an MPL combined with pooling applied to the output of the transformer block.

There shall be separate instrument heads for drums, bass, pad, and rhythm. This distinction allows adding or removing heads in the future without changing the entire architecture.

Each instrument head shall return a constant specified number of predicted tokens in the same format as input tokens for the specific part.

The network shall be auto-regressive in the sense that it memorizes all its outputs and presents the outputs in the input.

# Non-functional requirements

The application shall recognize the following keyboards:

- Roland FP-Family, specifically FP-90
- Korg PaX-Family, specifically Korg PaX5

The application shall run in real time and provide the output in less than 10 ms on a Mac M1 using full GPU acceleration.

# Training

The human performance is the primary input to the network.

The accompaniment parts (drums, bass, pad and rhythm) are the prediction targets.

## Data specification

The training set shall be split in folders according to the genre. The folders name shall exactly match the genre name used as a label for training. 

For example, on top level, folders like "jazz", "pop", etc. are available.

Each genre shall contain folders containing one specific genre variation.

For example, on the level of "jazz", you can find variations like "bebop" or "swing". They resemble style variations which a experienced user expects on an entertainer keyboard.

Each genre variation folder shall contain .json files containing training data for each specific instance.

Each .json file shall be a list of synchronized events of the full recording in the order of time.

The events in the .json shall be dictionaries with the shared keys

- "part" : Part of the event, which is one of  "all", "human", "drums", "bass", "pad", "rhythm"
- "time" : Global time since the start of the recording
- "type" : Event type, which is one of "note_on", "note_off", "chord", "beat", "variation"

Note events with type "note_on" and "note_off" shall have additional fields

- "pitch" : Pitch of the note as a number between 0 and 128
- "velocity" : Velocity of the note as a number between 0 and 128

Events with non-note type only define structure in the predicted music played by the network. They support playing but have no influence on the actual music produced by the software.

Events of type "chord" shall have part "all" and have additional fields

- "phrase" : Phrase written as a sequence of roles separated by "_" and a suffix with additional qualifier, or "unknown"
- "chord" : Chord with extensions in the standard music notation, e.g. "Emin7b5add9". The extensions shall be written in the increasing order.
- "position": Position inside the phrase as a number between the phrase parts or zero

The "phrase" field defines a fixed size sequence of chord functions. 

The possible functions shall be

- "I", "II", the main positions in the respective diatonic scale
- Modifiers like "b" and "#"
- Substitutions for other chords marked by "s"

A typical phrase is for example "II-Vs-I" meaning that it is a II-V-I with V being substituted by another chord, for example by a tritone. The actual type of the chord is written in the field "chord" of the same message.

Events of type "beat" shall have part "all" and the fields

- "bar" : Number of the bar from the start of the recording
- "bpm" : Beats per minute. This implicitly defines the time to the next bar or beat
- "signature" : Written out as N over M separated by a slash, e.g. "3/4"
- "beat" : Number between 1 and N

Events of type "variation" shall have part "all" and the fields

- "variation": Variation written out including "silence", "intro", "ending", "verse", "chorus", "bridge", "fill"
- "intensity": Intensity of the variation "silence", "soft", "moderate", "hard"

The training shall contain variations for musical phrases and tunes. The variations are named exactly according to their variation name used for training with the suffix "_phrase". The tunes are named by name with the suffix "_tune".

All data sets shall contain 5 parts including human play, drums, bass, pad, and rhythm.

The musical phrases contain variations of phrases important for the genre. The tunes contain complete songs from beginning to the end or their parts.

## Training procedure

The training shall occur in batches of training samples of predefined length [BATCH_LENGTH]. Each sample is a moment in time of a single recording.

For a global time t_curr of the sample each sample with the global time t_samp shall be marked with a relative time t = t_samp - t_curr. 

The time shall be encoded by t_enc = tanh([TIME_STRETCH]*t) to [-1, 1], where [TIME_STRETCH] is a hyper-parameter defining the sensitivity of the network to past events.

The times for the samples shall be recomputed during training and inference for all events.

The model shall receive in a sample all events of all parts from a specified number of seconds [MAX_INPUT_TIME] but not more than [MAX_INPUT_TOKENS] in the past including the events played by the accompaniment as input in a sample.

The model shall receive in a sample the desire containing the genre, genre variation, speed, chord, and the additional input like start, stop, etc. All of the inputs shall have a state "empty", which makes them irrelevant as input.

The model shall predict maximum [MAX_OUTPUT_TOKENS] all events for each part from a specified number of seconds into the future.

The model shall not receive future events or future accompaniment target events as input.

Each sample shall be up- or down-scaled by a maximum specified number [MAX_SCALE_VARIATION] of semitones. The actual scale shall be noted in the sample.

Each sample shall be slowed down or speeded up by a maximum specified number [MAX_SPEED_VARIATION] of BPMs. The actual number of BPMs shall be noted in the sample.

Each sample shall contain a pause of the human input for a specified number of bars, which is selected randomly with Laplace probability of [PAUSE_PROBABILITY].
