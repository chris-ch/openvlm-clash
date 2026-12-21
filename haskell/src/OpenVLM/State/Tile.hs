-- | Four lanes with their part of the state memory. Eight tiles make 32 lanes.
--
-- In one cycle a lane reads a value m, makes the new value round((m * keep + change * factor) / 2^22), stores it, and
-- adds the new value times an element of K and of Q to two running sums. The factors are the same for all lanes. They
-- pass from tile to tile with one register in between, so no signal has to cross the chip.
module OpenVLM.State.Tile
  ( Beat(..), idleBeat, Access(..), Sums, tile
  ) where

import Clash.Annotations.SynthesisAttributes (Attr(StringAttr), annotate)
import Clash.Prelude
import OpenLLM.Arithmetic (delayLine, flagDelay)
import OpenVLM.State.Format

-- | One group of one row, with the factors in the cycles in which the lanes need them: `keep` 3 cycles after the
-- address, `change` 4, and the two others 7.
data Beat = Beat
  { valid    :: Bool
  , slot     :: Slot
  , group    :: Group
  , row      :: Row
  , keep     :: Signed 27
  , change   :: Signed 27
  , keyFactor   :: Signed 25
  , queryFactor :: Signed 25
  } deriving (Generic, NFDataX, Show, Eq)

idleBeat :: Beat
idleBeat = Beat { valid = False, slot = 0, group = 0, row = 0, keep = 0, change = 0, keyFactor = 0, queryFactor = 0 }

-- | Loading and unloading. Only the bank of the last command cannot be fetched from.
data Access = Access
  { store :: Maybe (Slot, Group, Row, Vec 4 (Signed 16))
  , fetch :: (Slot, Group, Row)
  } deriving (Generic, NFDataX, Show, Eq)

-- | K times state and Q times state, for four columns.
type Sums = Vec 2 (Vec 4 (Signed 48))

-- A module of its own: Clash cannot place these lanes inline.
{-# OPAQUE tile #-}
tile
  :: forall dom. HiddenClockResetEnable dom
  => Signal dom Bit                                   -- ^ the bank in use
  -> Signal dom Access
  -> Signal dom (Maybe (Group, Vec 4 (Signed 18)))    -- ^ write the change of these columns
  -> Signal dom Beat
  -> ( Signal dom (Vec 4 (Signed 16))                 -- ^ fetched, 3 cycles after the request
     , Signal dom (BitVector 15)                      -- ^ magnitude bits of the new values, 9 cycles after the beat
     , Signal dom Sums )                              -- ^ 10 cycles after the beat
tile bankInUse access changeWrite beat = (fetched, bits, sums)
 where
  pipe :: NFDataX a => a -> Signal dom a -> Signal dom a
  pipe = delay

  place :: (Slot, Group, Row) -> Unsigned 12
  place (s, g, r) = bitCoerce (truncateB s :: Unsigned 3, g, r)
  bankOf :: Slot -> Bit
  bankOf = msb

  address = (\Beat{slot, group, row} -> (slot, group, row)) <$> beat
  writeAddress = delayLine d8 (0, 0, 0) address
  writing = flagDelay d8 (valid <$> beat)

  banks :: Vec 2 (Signal dom (Vec 4 (Signed 16)))
  banks = map bank (0 :> 1 :> Nil)
  bank b = pipe (repeat 0) (pipe (repeat 0) (blockRamU NoClearOnReset (SNat @4096) (const (errorX "state not written")) readPlace write))
   where
    readPlace = (\used a Access{fetch} -> place (if used == b then a else fetch)) <$> bankInUse <*> address <*> access
    write = storage <$> bankInUse <*> writing <*> writeAddress <*> new <*> access
    storage used now a v Access{store}
      | used == b && now = Just (place a, v)
      | otherwise = case store of
          Just (s, g, r, v') | bankOf s == b -> Just (place (s, g, r), v')
          _                                  -> Nothing
  ofBank used v = if used == 0 then v !! (0 :: Index 2) else v !! (1 :: Index 2)
  old = ofBank <$> bankInUse <*> bundle banks
  fetched = ofBank <$> (complement <$> bankInUse) <*> bundle banks

  -- Cycle 3: the old values and `keep`. Cycle 4: the change and `change`.
  -- Zero at first: the first sweep has no change yet, and an unknown value times zero would be unknown in simulation.
  changes = blockRam (replicate d4 (repeat 0)) (delayLine d3 0 (group <$> beat)) changeWrite

  news :: Vec 4 (Signal dom (Signed 16))
  news = zipWith updated (unbundle old) (unbundle changes)
  updated m c = pipe 0 (rounding <$> total)
   where
    kept = pipe 0 (mul <$> pipe 0 m <*> pipe 0 (keep <$> beat)) :: Signal dom (Signed 43)
    withHalf = pipe 0 ((\p -> resize p + (1 `shiftL` 21)) <$> kept) :: Signal dom (Signed 48)
    added = pipe 0 (mul <$> pipe 0 c <*> pipe 0 (change <$> beat)) :: Signal dom (Signed 45)
    total = pipe 0 ((\p q -> p + resize q) <$> withHalf <*> added)
    -- The new exponent leaves room for the largest value, so nothing is clipped.
    rounding t = truncateB (t `shiftR` 22)
  new = bundle news

  bits = pipe 0 (fold (.|.) . map magnitudeBits <$> new)

  first = flagDelay d9 ((\Beat{row} -> row == 0) <$> beat)
  sums = bundle (map (\f -> bundle (map (runningSum f) news)) ((keyFactor <$> beat) :> (queryFactor <$> beat) :> Nil))
  runningSum :: Signal dom (Signed 25) -> Signal dom (Signed 16) -> Signal dom (Signed 48)
  runningSum f m = total
   where
    product' = pipe 0 (mul <$> pipe 0 f <*> m) :: Signal dom (Signed 41)
    total = annotate (StringAttr "use_dsp" "yes" :> Nil) $
      pipe 0 ((\new' p t -> resize p + (if new' then 0 else t)) <$> first <*> product' <*> total)
