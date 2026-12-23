"""Run the selected benchmark conditions for the specified seeds."""
import argparse
from _benchmark import HOUSE, check_audio, check_house, generate, options, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser, batch=True, gpu=True)
    args = parser.parse_args()
    pairs = selected(args)
    if "A" in args.conditions:
        check_house()
        print("A uses the same E15 House motion for every track. No inference required.")
        for case, key in pairs:
            if key != "A":
                continue
            folder = args.run_dir / "raw" / f"seed{args.seeds[0]}" / case["id"] / "A"
            folder.mkdir(exist_ok=True, parents=True)
            dst = folder / "motion.npz"
            if not dst.exists():
                with dst.open("xb") as output:
                    output.write(HOUSE.read_bytes())
            check_house(dst)

    for case, key in pairs:
        if key != "A":
            check_audio(case, args.run_dir)
    for seed in args.seeds:
        for case, key in pairs:
            if key == "A":
                continue
            prompt = "" if key == "B" else case["prompts"][key]["text"]
            folder = args.run_dir / "raw" / f"seed{seed}" / case["id"] / key
            generate(case, key, seed, prompt, folder, args)
    print(f"Ready to export {len(pairs)} inputs per seed in {args.run_dir}")


if __name__ == "__main__":
    main()

