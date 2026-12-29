-- | The registers through which the processor drives the chip, on the bus of openllm-clash. The processor writes a setting,
-- field after field, then starts one stage; the finished bit, and the interrupt, rise when that stage is idle again. Their addresses
-- are in "OpenVLM.Board.RegisterMap".
module OpenVLM.Board.Registers
  ( Windows(..), registers, encoderSetting, languageSetting
  ) where

import Clash.Prelude
import Data.Maybe (isJust)
import OpenVLM.Board.Axi (LiteIn, LiteOut)
import OpenVLM.Board.MemoryPorts (Page, PortErrors(..))
import OpenVLM.Board.RegisterBus (WordAddress, registerBus)
import OpenVLM.Board.RegisterMap (encoderBit, finishedBit, identification, languageBit, version, wordAddress)
import OpenVLM.Memory (Address)
import qualified OpenVLM.Board.RegisterMap as Map
import qualified OpenVLM.Vision.Layers as Vision
import qualified OpenVLM.Language.Layers as Language

-- | Where the chip's memory is: the lower window from 'lower', and the beats before 'border' in the upper window from 'upper'
-- (see "OpenVLM.Board"). Starts divided by 4,096.
data Windows = Windows
  { lower :: Page
  , upper :: Page
  , border :: Address
  } deriving (Generic, NFDataX, Show, Eq)

registers
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom LiteIn
  -> Signal dom Vision.Progress
  -> Signal dom Language.Progress
  -> Signal dom Bool                        -- ^ the chip takes a beat from memory
  -> Signal dom PortErrors
  -> Signal dom Language.Best
  -> ( Signal dom LiteOut
     , Signal dom (Maybe Vision.Start)
     , Signal dom (Maybe Language.Start)
     , Signal dom Windows
     , Signal dom Bool )                    -- ^ interrupt: finished
registers bus vision language taken errors best = (answer, encoderStart, languageStart, places, finished)
 where
  (answer, written, readAt) = registerBus bus value

  -- The settings: 16 words each, kept as they were written.
  setting :: Map.Register -> Signal dom (Vec 16 (BitVector 32))
  setting first = r
   where
    r = register (repeat 0) ((\w old -> case w of
          Just (a, v) | a >= wordAddress first && a < wordAddress first + 16 -> replace (slice d3 d0 a) v old
          _ -> old) <$> written <*> r)
  encoderWords = setting Map.EncoderStart
  languageWords = setting Map.LanguageStart
  word :: Map.Register -> Signal dom (BitVector 32)
  word r = v where v = register 0 ((\w old -> case w of { Just (a, x) | a == wordAddress r -> x; _ -> old }) <$> written <*> v)
  image = word Map.Image
  places = (\i u s -> Windows (unpack (truncateB i)) (unpack (truncateB u)) (unpack (truncateB s))) <$> image <*> word Map.Upper <*> word Map.Window

  -- A start is taken only while neither stage works. The encoder's bit wins if both are set.
  control = (\w a -> case w of { Just (a', v) | a' == wordAddress Map.Control && not a -> Just v; _ -> Nothing }) <$> written <*> active
  encoderStart = register Nothing ((\c ws -> c >>= \v -> if testBit v encoderBit then Just (encoderSetting ws) else Nothing) <$> control <*> encoderWords)
  languageStart = register Nothing ((\c ws -> c >>= \v -> if testBit v languageBit && not (testBit v encoderBit) then Just (languageSetting ws) else Nothing)
                                    <$> control <*> languageWords)
  started = (\e l -> isJust e || isJust l) <$> encoderStart <*> languageStart

  -- The chip reports a stage busy a cycle or two after its start: a stage has ended once it was busy and is idle again.
  encoderBusy = (/= Vision.Idle) . Vision.step <$> vision
  languageBusy = (/= Language.Idle) . Language.step <$> language
  busy = (||) <$> encoderBusy <*> languageBusy
  -- The cycle in which a start is written.
  starting = maybe False (\v -> testBit v encoderBit || testBit v languageBit) <$> control
  active = register False ((\s a e -> s || (a && not e)) <$> starting <*> active <*> ended)
  begun = register False ((\s a b old -> not s && (old || (a && b))) <$> starting <*> active <*> busy <*> begun)
  ended = (\a b old -> a && old && not b) <$> active <*> busy <*> begun
  finished = register False ((\w s e old -> case w of
      _ | e         -> True
        | s         -> False
      Just (a, v) | a == wordAddress Map.Status && testBit v finishedBit -> False
      _ -> old) <$> written <*> started <*> ended <*> finished)

  counter :: Signal dom Bool -> Signal dom (Unsigned 32)
  counter event = n where n = register 0 ((\s e v -> if s then 0 else if e then v + 1 else v) <$> started <*> event <*> n)
  cycles = counter active
  beats = counter (register False taken)

  -- First the place in all lists, then the list. The first list starts at word 64.
  fromEach = register (repeat Nothing) ((\a -> map (\l -> (l ++ repeat Nothing :: Vec 32 (Maybe Language.Candidate)) !! (unpack (slice d5 d1 a) :: Unsigned 5)))
                                        <$> readAt <*> best)
  candidate = register Nothing ((\a c -> c !! (unpack (slice d7 d6 a) - 1 :: Unsigned 2)) <$> readAt <*> fromEach)
  plain = register 0 (plainValue <$> readAt <*> places <*> errors <*> finished <*> encoderBusy <*> languageBusy <*> cycles <*> beats
                                 <*> vision <*> language <*> encoderWords <*> languageWords)
  value = (\a v c -> if a < wordAddress Map.Candidates || a >= wordAddress Map.Candidates + 256 then v else case c of
    Nothing -> 0
    Just (Language.Candidate t l) | testBit a 0 -> pack (resize l :: Signed 32)
                                  | otherwise   -> 1 ++# (0 :: BitVector 13) ++# pack t) <$> readAt <*> plain <*> candidate

plainValue
  :: WordAddress -> Windows -> PortErrors -> Bool -> Bool -> Bool -> Unsigned 32 -> Unsigned 32 -> Vision.Progress -> Language.Progress
  -> Vec 16 (BitVector 32) -> Vec 16 (BitVector 32) -> BitVector 32
plainValue a i (PortErrors r w) f e l k b vision language es ls
  | a == wordAddress Map.Identification = identification
  | a == wordAddress Map.Version        = version
  | a == wordAddress Map.Status         = 0 ++# pack l ++# pack e ++# pack w ++# pack r ++# pack f ++# pack (e || l)  -- in the order of the bits
  | a == wordAddress Map.Image          = zeroExtend (pack (lower i))
  | a == wordAddress Map.Upper          = zeroExtend (pack (upper i))
  | a == wordAddress Map.Window         = zeroExtend (pack (border i))
  | a == wordAddress Map.Cycles         = pack k
  | a == wordAddress Map.Beats          = pack b
  | a == wordAddress Map.Progress       = (0 :: BitVector 2) ++# pack (Language.layer language) ++# (0 :: BitVector 7) ++# pack (Vision.group vision)
                                            ++# (0 :: BitVector 3) ++# pack (Vision.layer vision)  -- bits 0, 8 and 24
  | inside Map.EncoderStart             = es !! slice d3 d0 a
  | inside Map.LanguageStart            = ls !! slice d3 d0 a
  | otherwise                           = 0
 where inside first = a >= wordAddress first && a < wordAddress first + 16

-- | The setting of the encoder from its 16 registers, field after field.
encoderSetting :: Vec 16 (BitVector 32) -> Vision.Start
encoderSetting ws = Vision.Start (f 0) (f 1) (f 2) (f 3) (f 4) (f 5) (f 6) (f 7) (f 8) (f 9) (f 10) (f 11) (f 12) (f 13)
 where
  f :: KnownNat n => Index 16 -> Unsigned n
  f n = resize (unpack (ws !! n) :: Unsigned 32)

-- | The setting of the language decoder from its 16 registers, field after field.
languageSetting :: Vec 16 (BitVector 32) -> Language.Start
languageSetting ws = Language.Start (f 0) (f 1) (f 2) (f 3) (f 4) (f 5) (f 6) (f 7) (f 8) (f 9) (f 10) (f 11) (f 12) (f 13) (f 14) (f 15)
 where
  f :: KnownNat n => Index 16 -> Unsigned n
  f n = resize (unpack (ws !! n) :: Unsigned 32)
