"""A fixed TES teacher over an unchanged, task-specific WordNet vocabulary.

Teacher predictions are cached from deterministic weak views before Stage 2.
The student predicts the same frozen anchors from strong views. Only the
student visual encoder receives this loss; inference stays on original UniMS.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .tes_unida import load_tes_features


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def parameter_fingerprint(model):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def warmup_weight(iteration, maximum, warmup_iterations):
    if maximum < 0 or warmup_iterations < 0:
        raise ValueError('TES auxiliary weight and warmup must be nonnegative')
    return maximum * (min(1., iteration / warmup_iterations) if warmup_iterations else 1.)


def fixed_teacher_kl(student_features, anchors, teacher_probabilities, temperature):
    if temperature <= 0:
        raise ValueError('TES consistency temperature must be positive')
    logits = F.normalize(student_features.float(), dim=-1) @ anchors.detach().float().T
    return F.kl_div(F.log_softmax(logits / temperature, dim=-1),
                    teacher_probabilities.detach().float(), reduction='batchmean')


def validate_cache(cache, classnames, image_paths, temperature):
    if list(cache['classnames']) != list(classnames):
        raise ValueError('TES teacher vocabulary differs from fixed Stage-2 vocabulary')
    if list(cache['image_paths']) != list(image_paths):
        raise ValueError('TES teacher image order differs from target training image order')
    if abs(float(cache['temperature']) - temperature) > 1e-8:
        raise ValueError('TES teacher/student temperature configuration mismatch')
    probabilities = cache['probabilities']
    if (probabilities.shape != (len(image_paths), len(classnames))
            or not torch.isfinite(probabilities).all()
            or (probabilities < 0).any()
            or not torch.allclose(probabilities.sum(-1), torch.ones(len(image_paths)), atol=1e-5)):
        raise ValueError('Invalid TES teacher probability cache')


@torch.no_grad()
def prepare_teacher_cache(trainer, checkpoint):
    model = trainer.model
    cfg = model.method_args.TESAux
    before = parameter_fingerprint(model)
    image_paths = list(trainer.datasets['test'][0].imgs)
    if image_paths != list(trainer.datasets['train'][1].imgs):
        raise ValueError('Target weak-view cache and training dataset order differ')
    visual, _ = model.init_memory(trainer.loaders['test'][0])
    pseudo, state = load_tes_features(model, checkpoint, visual, batch_size=64)
    names = list(model.discovered_classnames)
    anchors = model.embed_classnames(names, need_token=False)
    temperature = float(cfg.temperature)
    probabilities = (pseudo.float() @ anchors.float().T / temperature).softmax(-1)
    cache = {'probabilities': probabilities.cpu().detach(), 'anchors': anchors.cpu().detach(),
             'classnames': names, 'image_paths': image_paths, 'temperature': temperature,
             'teacher_checkpoint': str(checkpoint), 'target_loss_weight': 0.,
             'distill_temperature': state.get('distill_temperature', 1.),
             'teacher_model_fingerprint': before,
             'view': 'deterministic clip-none (resize, center crop)',
             'anchor_hash': tensor_hash(anchors), 'probability_hash': tensor_hash(probabilities)}
    validate_cache(cache, names, image_paths, temperature)
    if parameter_fingerprint(model) != before:
        raise RuntimeError('Teacher preparation changed initial student parameters')
    path = Path(trainer.info.log_dir) / 'tes_teacher_cache.pt'
    torch.save(cache, path)
    summary = {key: value for key, value in cache.items()
               if key not in ('probabilities', 'anchors', 'image_paths')}
    summary.update(target_images=len(image_paths), centers=len(names),
                   probability_entropy_mean=float((-(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1)).mean()))
    (path.parent / 'tes_teacher_cache.json').write_text(json.dumps(summary, indent=2))
    trainer.info.logger.info('Saved frozen TES teacher cache: %s', path)
    return path


def load_teacher_cache(model, cfg):
    cache = torch.load(cfg.cache, map_location='cpu')
    validate_cache(cache, model.discovered_classnames, model.datasets['train'][1].imgs,
                   float(cfg.temperature))
    if parameter_fingerprint(model) != cache['teacher_model_fingerprint']:
        raise ValueError('Student initialization differs from the frozen teacher encoder initialization')
    model.tes_aux_probabilities = cache['probabilities'].to(model.device).detach()
    model.tes_aux_anchors = cache['anchors'].to(model.device).detach()
    model.info.logger.info('TES auxiliary: immutable cache=%s, weight=%s, warmup=%s, temperature=%s',
                           cfg.cache, cfg.weight, cfg.warmup_iterations, cfg.temperature)


def initialize_pair_audit(model):
    cfg = model.method_args.get('TESAux', {})
    if not cfg.get('audit', False):
        return
    model.pair_audit = {'initial_model_fingerprint': parameter_fingerprint(model),
                        'classnames': list(model.discovered_classnames),
                        'num_clusters': int(model.num_clusters),
                        'estimated_shared': int(model.estimated_shared), 'batches': {}}
    save_pair_audit(model)


def save_pair_audit(model):
    path = Path(model.info.log_dir) / 'paired_audit.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(model.pair_audit, indent=2))
    temporary.replace(path)


def audit_batch(model, batches):
    if not hasattr(model, 'pair_audit') or model.iter_num not in (0, 1, 2, 1000, 5000, 9999):
        return
    model.pair_audit['batches'][str(model.iter_num)] = {
        'source_indices': batches[0]['data_info']['image_ind'].tolist(),
        'target_indices': batches[1]['data_info']['image_ind'].tolist(),
        'source_strong_hash': tensor_hash(batches[0]['aug'][0]),
        'target_weak_hash': tensor_hash(batches[1]['img']),
        'target_strong_hash': tensor_hash(batches[1]['aug'][0]),
        'torch_rng_before_templates': tensor_hash(torch.random.get_rng_state())}
    save_pair_audit(model)
