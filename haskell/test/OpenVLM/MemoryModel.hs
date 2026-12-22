-- | A model of DRAM for the tests of the sequencers: it answers late, pauses if asked to, and makes writes visible some cycles
-- after it accepts them. And reading, writing and comparing memory images as the Python programs write them.
module OpenVLM.MemoryModel
  ( Model(..), offered, accepting, acceptingWrite, visible, advance, states, list, beatsOf, bytesOf, differences
  ) where

import Clash.Prelude
import Clash.Signal.Internal (Signal((:-)))
import qualified Data.ByteString as B
import qualified Data.IntMap.Strict as M
import OpenVLM.Engine (Beat)
import OpenVLM.Memory (Burst(..), Write(..))
import qualified Prelude as P

-- | A memory that answers late, and with pauses if asked to. Writes become visible some cycles after they are accepted.
data Model = Model
  { contents :: M.IntMap Beat
  , coming   :: [(Int, Int)]        -- ^ cycle from which a beat may come, and its address
  , landing  :: [(Int, Write)]      -- ^ accepted writes, and when they become visible
  , cycles   :: Int
  , pauses   :: Bool
  }

delay', settle :: Int
delay' = 100
settle = 60

offered :: Model -> Maybe Beat
offered m = case coming m of
  (t, a) : _ | t <= cycles m && not (pauses m && cycles m `P.mod` 7 == 3) -> Just (M.findWithDefault 0 a (contents m))
  _ -> Nothing

accepting, acceptingWrite, visible :: Model -> Bool
accepting m = P.length (coming m) < 512 && not (pauses m && cycles m `P.mod` 11 == 5)
acceptingWrite m = not (pauses m && cycles m `P.mod` 5 /= 0)
visible m = P.null (landing m)

advance :: Model -> Maybe Burst -> Bool -> Maybe Write -> Model
advance m b t w = m { contents = landed, coming = queued, landing = waiting', cycles = cycles m + 1 }
 where
  now = cycles m
  queued = (if t then P.drop 1 else id) (coming m) P.++ case b of
    Just (Burst a n) | accepting m -> [ (now + delay', fromIntegral a + i) | i <- [0 .. fromIntegral n - 1] ]
    _ -> []
  waiting = landing m P.++ [ (now + settle, x) | Just x <- [w], acceptingWrite m ]
  (due, waiting') = P.span ((<= now) . P.fst) waiting
  landed = P.foldl (\c (_, x) -> M.alter (Just . merged x . maybe 0 id) (fromIntegral (place x)) c) (contents m) due
  merged (Write _ mask new) old = P.foldl (\v i -> if testBit mask i then (v .&. complement (byte i)) .|. (new .&. byte i) else v) old [0 .. 63]
  byte i = 255 `shiftL` (8 * i) :: Beat

states :: Model -> Signal System (Maybe Burst) -> Signal System Bool -> Signal System (Maybe Write) -> Signal System Model
states m ~(b :- bs) ~(t :- ts) ~(w :- ws) = m :- states (advance m b t w) bs ts ws

list :: Signal dom a -> [a]
list (x :- xs) = x : list xs

beatsOf :: B.ByteString -> M.IntMap Beat
beatsOf bytes = M.fromList [ (i, fromInteger (P.foldr (\x acc -> acc * 256 + toInteger x) 0 (B.unpack (B.take 64 (B.drop (64 * i) bytes)))))
                           | i <- [0 .. B.length bytes `P.div` 64 - 1], B.any (/= 0) (B.take 64 (B.drop (64 * i) bytes)) ]

-- | The memory as bytes, as the Python programs write it.
bytesOf :: Int -> M.IntMap Beat -> B.ByteString
bytesOf size m = B.pack [ fromIntegral ((toInteger (M.findWithDefault 0 i m) `P.div` (256 P.^ j)) `P.mod` 256) | i <- [0 .. size - 1], j <- [0 .. 63 :: Int] ]

-- | For each part of the memory: how many beats differ, and the first of them.
differences :: [(String, Int, Int)] -> M.IntMap Beat -> M.IntMap Beat -> [(String, Int, Int)]
differences parts found wanted =
  [ (name, P.length wrong, P.minimum wrong) | (name, a, b) <- parts
  , let wrong = [ i | i <- [a .. b - 1], M.findWithDefault 0 i found /= M.findWithDefault 0 i wanted ], not (P.null wrong) ]

