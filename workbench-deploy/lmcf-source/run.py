import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import FaceDataset, gaze360_records, mpii_records
from model import LMCFNet, angular_error, multilevel_loss, predict_angles


def write_result(path, value, writer):
    temporary = path.with_suffix(path.suffix + '.tmp')
    writer(value, temporary)
    temporary.replace(path)


def write_json(path, value):
    write_result(path, value, lambda data, file: file.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'))


def data_loader(records, args, device, training=False):
    dataset = FaceDataset(records, augment=training, limit=args.limit)
    batch_size = args.batch_size if training else args.eval_batch_size
    return DataLoader(dataset, batch_size=batch_size, shuffle=training,
                      num_workers=args.workers, pin_memory=device.type == 'cuda')


@torch.inference_mode()
def evaluate(model, loader, device, amp):
    model.eval()
    counts = defaultdict(int)
    totals = defaultdict(float)
    for images, angles, subjects in loader:
        with precision(device, amp):
            outputs = model(images.to(device, non_blocking=True))
        errors = angular_error(predict_angles(outputs), angles.to(device)).tolist()
        for subject, error in zip(subjects, errors):
            totals[subject] += error
            counts[subject] += 1
    count = sum(counts.values())
    participants = {key: {'samples': counts[key], 'mean_angular_error_deg': totals[key] / counts[key]}
                    for key in sorted(counts)}
    return {'samples': count, 'mean_angular_error_deg': sum(totals.values()) / count,
            'subject_mean_angular_error_deg': sum(
                row['mean_angular_error_deg'] for row in participants.values()) / len(participants),
            'groups': participants}


def precision(device, amp):
    return torch.autocast('cuda', dtype=torch.bfloat16) if amp and device.type == 'cuda' else nullcontext()


def train(model, args, device):
    last = args.output / 'last.pt'
    best = args.output / 'best.pt'
    if not args.resume and (last.exists() or best.exists()):
        raise FileExistsError(f'输出目录已有训练权重：{args.output}，请指定 --resume 或新目录')
    training = data_loader(gaze360_records(args.gaze360, 'train'), args, device, training=True)
    validation = data_loader(gaze360_records(args.gaze360, 'val'), args, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, betas=(0.9, 0.999), weight_decay=1e-5)
    start = 1
    history = []
    best_error = float('inf')
    config = {key: getattr(args, key) for key in ('batch_size', 'accumulate', 'limit', 'seed')}
    if args.resume:
        state = torch.load(last, map_location=device, weights_only=True)
        if state['config'] != config:
            raise ValueError('恢复训练时请沿用原来的批大小、累积步数、样本限制和随机种子')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        history = state['history']
        start, best_error = state['epoch'] + 1, state['best_error']
    print(f'Gaze360 train={len(training.dataset)} val={len(validation.dataset)} device={device}', flush=True)
    for epoch in range(start, args.epochs + 1):
        random.seed(args.seed + epoch)
        torch.manual_seed(args.seed + epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        group_samples = 0
        for step, (images, angles, _) in enumerate(training, start=1):
            images = images.to(device, non_blocking=True)
            angles = angles.to(device, non_blocking=True)
            with precision(device, args.amp):
                loss = multilevel_loss(model(images), angles)
            if not torch.isfinite(loss):
                raise RuntimeError(f'第 {epoch} 轮第 {step} 批损失非有限值')
            batch_samples = angles.shape[0]
            (loss * batch_samples).backward()
            total += loss.detach().item() * batch_samples
            group_samples += batch_samples
            if step % args.accumulate == 0 or step == len(training):
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.div_(group_samples)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                group_samples = 0
            if step == 1 or step % 100 == 0:
                print(f'epoch={epoch} batch={step}/{len(training)} loss={loss.item():.5f}', flush=True)
        result = evaluate(model, validation, device, args.amp)
        error = result['mean_angular_error_deg']
        row = {'epoch': epoch, 'train_loss': total / len(training.dataset), 'gaze360_val_deg': error}
        history.append(row)
        if error < best_error:
            best_error = error
            write_result(best, {'model': model.state_dict(), 'epoch': epoch,
                                'gaze360_val_deg': error, 'config': config}, torch.save)
        state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'epoch': epoch,
                 'best_error': best_error, 'history': history, 'config': config}
        write_result(last, state, torch.save)
        write_json(args.output / 'history.json', history)
        print(json.dumps(row), flush=True)
    return best


def main():
    parser = argparse.ArgumentParser(description='LMCF-Net 视线估计训练与跨数据集检验')
    parser.add_argument('mode', choices=('pipeline', 'train', 'evaluate'))
    parser.add_argument('--gaze360', type=Path)
    parser.add_argument('--mpii', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--accumulate', type=int, default=1)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='仅用于小样本流程核验')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--amp', action='store_true', help='在支持的 CUDA GPU 上使用 BF16')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_batch_size, args.accumulate) < 1 or args.workers < 0:
        parser.error('轮数、批大小、累积步数至少为 1，进程数至少为 0')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit 至少为 1')
    if args.mode in ('pipeline', 'train') and not args.gaze360:
        parser.error('训练需要 --gaze360')
    if args.mode in ('pipeline', 'evaluate') and not args.mpii:
        parser.error('检验需要 --mpii')
    if args.mode == 'evaluate' and not args.checkpoint:
        parser.error('单独检验需要 --checkpoint')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA 不可用，请检查平台的 PyTorch GPU 环境')
    if args.amp and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        parser.error('--amp 需要支持 BF16 的 CUDA GPU')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = LMCFNet().to(device)
    checkpoint = args.checkpoint
    if args.mode in ('pipeline', 'train'):
        checkpoint = train(model, args, device)
    if args.mode in ('pipeline', 'evaluate'):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        metrics = {'checkpoint': str(checkpoint), 'epoch': state['epoch'],
                   'training_sample_limit': state['config']['limit'],
                   'evaluation_sample_limit': args.limit}
        if args.gaze360:
            metrics['gaze360_test'] = evaluate(
                model, data_loader(gaze360_records(args.gaze360, 'test'), args, device), device, args.amp)
        metrics['mpiifacegaze'] = evaluate(
            model, data_loader(mpii_records(args.mpii), args, device), device, args.amp)
        write_json(args.output / 'metrics.json', metrics)
        print(json.dumps(metrics, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
