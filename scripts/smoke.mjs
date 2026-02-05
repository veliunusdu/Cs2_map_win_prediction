import HLTV from "hltv";

async function main() {
  console.log("smoke: started");
  console.log("has getMatchesStats:", typeof HLTV.getMatchesStats);
  console.log("has getMatchStats:", typeof HLTV.getMatchStats);
  console.log("has getMatch:", typeof HLTV.getMatch);
}

main().catch((e) => {
  console.error("smoke: error", e);
  process.exit(1);
});
