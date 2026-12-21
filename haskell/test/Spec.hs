module Spec (main) where

import Clash.Prelude

import Test.Hspec
import qualified OpenVLM.StateSpec (spec)

main :: IO ()
main = hspec OpenVLM.StateSpec.spec
