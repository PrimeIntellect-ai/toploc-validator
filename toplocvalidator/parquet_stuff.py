import pyarrow.dataset as ds
from pathlib import Path
import torch
import logging

logger = logging.getLogger(__name__)


def load_parquet_other_checks(file: Path) -> bool:
    dataset = ds.dataset(file, format="parquet")
    required_columns = [
        "input_tokens",
        "output_tokens",
        "advantages",
        "rewards",
        "input_logprobs",
        "output_logprobs",
        "task_rewards",
        "length_penalties",
        "target_lengths",
    ]

    for batch in dataset.scanner(columns=required_columns, batch_size=32).to_batches():
        if not all(col in batch.column_names for col in required_columns):
            logger.error(
                f"Missing columns for file {file} columns: {batch.column_names}"
            )
            return False
        for (
            in_token,
            out_token,
            in_logprob,
            out_logprob,
            advantage,
            reward,
            task_reward,
            length_penalty,
            target_length,
        ) in zip(
            batch["input_tokens"],
            batch["output_tokens"],
            batch["input_logprobs"],
            batch["output_logprobs"],
            batch["advantages"],
            batch["rewards"],
            batch["task_rewards"],
            batch["length_penalties"],
            batch["target_lengths"],
        ):
            try:
                input_ids = torch.tensor(in_token.as_py())
                output_ids = torch.tensor(out_token.as_py())
                in_logprobs = torch.tensor(in_logprob.as_py())
                out_logprobs = torch.tensor(out_logprob.as_py())

                ids = torch.cat([input_ids, output_ids], dim=0)
                logprobs = torch.cat([in_logprobs, out_logprobs], dim=0)
                loss_mask = torch.cat(
                    [torch.zeros(len(input_ids)), torch.ones(len(output_ids))], dim=0
                ).int()

                adv_value = advantage.as_py()
                reward_value = reward.as_py()

                adv = torch.tensor([adv_value] * len(ids))  # advantage

                data = {
                    "input_ids": ids,
                    "advantages": adv,
                    "rewards": reward_value,
                    "loss_mask": loss_mask,
                    "logprobs": logprobs,
                    "task_rewards": task_reward.as_py(),
                    "length_penalties": length_penalty.as_py(),
                    "target_lengths": target_length.as_py(),
                }

                # TODO: Set actual threshold
                if data["rewards"] < -100 or data["rewards"] > 1.1:
                    logger.error(
                        f"Reward out of range for file {file} reward: {data['rewards']}"
                    )
                    return False
                if (data["advantages"] < -100).any() or (
                    data["advantages"] > 100
                ).any():
                    logger.error(
                        f"Advantage out of range for file {file} advantage: {data['advantages']}"
                    )
                    return False

            except Exception as e:
                print(e)
                return False
    else:
        return True


if __name__ == "__main__":
    print(
        load_parquet_other_checks(Path("3169c54a-6425-4801-80d0-657726c31ac9.parquet"))
    )
