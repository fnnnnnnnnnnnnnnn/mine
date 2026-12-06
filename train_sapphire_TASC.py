# Author: Weinan He
# Mail: Sapphire9877@gmail.com
# ----------------------------------------------


import copy
import numpy as np
from math import log
import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast as autocast
import os.path as osp
import json
from pathlib import Path
from sklearn.metrics import roc_auc_score


from train_sapphire_CLIPLoRABase import BasicInfo
from train_sapphire_TASCBase import TASCBaseTrainer, TASCBase
from train_sapphire_TASCBase import get_prototypes, get_entropy, unravel_indices
from sapphire.train.tes_unida import train_tes_unida, load_tes_features
from sapphire.train.tes_semantic_search import tes_semantic_search as run_tes_semantic_search
from sapphire.train.tes_continuous import build_continuous_centers, encode_cluster_tokens
from sapphire.train.tes_manifold import cross_modal_kl, discover_manifold_nouns
from sapphire.train.tac_retrieval import retrieve_tac_nouns
from sapphire.models.feature_projection import FeatureProjectionBank, visual_features_with_patches
from sapphire.train.tes_auxiliary import (
    audit_batch, fixed_teacher_kl, initialize_pair_audit, load_teacher_cache,
    parameter_fingerprint, prepare_teacher_cache, warmup_weight,
)

from sapphire.datasets import *
from sapphire.models import *
from sapphire.train import *
from sapphire.test import *
from sapphire.utils import *



class TASCTrainer(TASCBaseTrainer):

    def build_model(self):
        self.model = TASC(self.info)

    def train(self):
        tes_cfg = self.info.conf.method_args.get('TES')
        preparing = bool(self.info.conf.control.get('prepare_tes_aux_only', False))
        before = parameter_fingerprint(self.model) if preparing else None
        if tes_cfg is not None and tes_cfg.get('enabled', False):
            self.model.tes_checkpoint = train_tes_unida(self)
        if preparing:
            if parameter_fingerprint(self.model) != before:
                raise RuntimeError('TES pretraining changed the initial student parameters')
            self.model.loaders, self.model.datasets = self.loaders, self.datasets
            self.model.before_training()
            prepare_teacher_cache(self, self.model.tes_checkpoint)
            return
        if self.info.conf.control.get('search_only', False):
            self.device = torch.device('cuda')
            self.iter_num = 0
            self.model.to(self.device)
            self.model.loaders, self.model.datasets = self.loaders, self.datasets
            self.model.before_training()
            self.test(0)
            return
        super().train()


    def test(self, iter_num):
        loaders = self.loaders['test']
        self.model.before_testing()
        if self.model.fpl_enabled:
            self.model.build_fpl_bank(self.datasets['train'][0])

        for loader_ind in range(len(loaders)):
            self.info.logger.info(f"Testing, loader:{loader_ind}")
            all_results = {}
            first_predict = True
            loader_iter = iter(loaders[loader_ind])
            for _ in range(len(loaders[loader_ind])):
                batched_inputs = next(loader_iter)
                results = self.model.predict(batched_inputs)
                if first_predict:
                    keys = results.keys()
                    for key in keys:
                        all_results[key] = []
                    first_predict = False 
                for key in keys:
                    all_results[key].append(results[key].cpu())
            
            known_scores = torch.cat(all_results["known_scores"])
            gt_labels = torch.cat(all_results["gt_labels"])
            predict_labels = torch.cat(all_results["predict_labels_without_unknown"])
            predict_labels_without_unknown = copy.deepcopy(predict_labels)
            known_scores = (known_scores - known_scores.min()) / \
                           (known_scores.max() - known_scores.min()).clamp_min(1e-12)

            ## Determine the threshold to detect unknown samples
            weights_init = np.array([self.model.estimated_shared, \
                                    self.model.num_clusters - \
                                    self.model.estimated_shared])
            weights_init = np.maximum(weights_init, 1e-3)
            weights_init = weights_init / weights_init.sum()

            thr = gmm_threshold(known_scores, 
                                weights_init, 
                                self.model.fixed_weights,
                                thr_curr=self.thr_curr,
                                )

            ## Evaluate
            self.thr_curr = thr
            known_mask = known_scores > thr
            predict_labels[~known_mask] = self.info.num_classes
            
            bs = len(all_results["gt_labels"][0])
            self.evaluate(loader_ind, 
                          all_results["gt_labels"], 
                          all_results["logits"], 
                          all_results["feat"], 
                          torch.split(known_scores, bs), 
                          torch.split(predict_labels, bs),
                          torch.split(predict_labels_without_unknown, bs))
            
            self.print_key_metric(iter_num, loader_ind)
            self.get_multiple_unknown_scores(loader_ind, all_results, gt_labels)
            self.save_metric(iter_num)
            self.writer_known_score_hist(iter_num, known_scores, gt_labels)

        self.model.after_testing()

    
def gmm_threshold(known_scores, 
                  weights_init,
                  fixed_weights,
                  thr_curr = None,
                  reset_weights = True,
                  momentum = 0.5
                  ):
    _scores = known_scores.unsqueeze(1)
    _scores = torch.nan_to_num(_scores, nan=0.5, posinf=1, neginf=0)

    gm = CustomGaussianMixture(n_components=2,
                                random_state=0,
                                weights_init=weights_init,
                                means_init=np.array([[0.75], [0.25]]),
                                covariance_type="spherical",
                                fixed_weights=fixed_weights,
                                verbose=False,
                                verbose_interval=1,
                                n_init=3).fit(_scores)
    mi, ma = gm.means_.min(), gm.means_.max()
    print(f"gm.means_: {gm.means_.squeeze()}, gm.weights_: {gm.weights_}, "
          f"gm.covariance_: {gm.covariances_}")

    # reset the weights to balance the OS* and UNK (see our Appendix)
    if reset_weights:
        gm.weights_ = np.array([0.5, 0.5])
    
    # calculate the threshold
    rang = np.array([i for i in np.arange(mi, ma, 0.001)]).reshape(-1, 1)
    temp = gm.predict(rang)
    thr_new = np.array(temp).mean()*(ma - mi) + mi
    thr_curr = thr_new if thr_curr is None else thr_curr
    thr = (1 - momentum)*thr_new + momentum*thr_curr

    print(f"thr: {thr:0.2f}, thr_curr: {thr_curr:0.2f}, "
          f"thr_new: {thr_new:0.2f}")

    return thr



class TASC(TASCBase):

    def build_model(self):
        super().build_model()
        width = self.clip_model_token_embedding.embedding_dim
        words = int(self.method_args.get('TES', {}).get('num_words', 7))
        self.register_buffer('continuous_cluster_tokens', torch.empty(0, words, width))
        self.register_buffer('continuous_source_indices', torch.empty(0, dtype=torch.long))
        self.register_buffer('tes_aux_probabilities', torch.empty(0), persistent=False)
        self.register_buffer('tes_aux_anchors', torch.empty(0), persistent=False)
        self.register_buffer('tes_manifold_pseudo', torch.empty(0), persistent=False)
        self.fpl_cfg = self.method_args.get('FPL', {})
        self.fpl_enabled = bool(self.fpl_cfg.get('enabled', False))
        self.fpl_bank = None
        if self.fpl_enabled:
            for key in ('shots_per_class', 'patches_per_image', 'batch_size'):
                if int(self.fpl_cfg.get(key, 0)) <= 0:
                    raise ValueError(f'FPL.{key} must be positive')
            if float(self.fpl_cfg.get('temperature', 0)) <= 0:
                raise ValueError('FPL.temperature must be positive')
            if float(self.fpl_cfg.get('ridge', 0)) <= 0:
                raise ValueError('FPL.ridge must be positive')
            if not 0 <= float(self.fpl_cfg.get('fusion_weight', -1)) <= 1:
                raise ValueError('FPL.fusion_weight must be in [0, 1]')

    @torch.no_grad()
    def build_fpl_bank(self, source_dataset):
        """Rebuild supports after LoRA changes, using source labels only."""
        if not self.fpl_enabled:
            return
        self.backbone.eval()
        transform = get_data_transforms('clip-none', self.info.conf.model.name)
        shots = int(self.fpl_cfg.shots_per_class)
        selected = {i: [] for i in range(len(self.classnames_split['source']))}
        for path, label in zip(source_dataset.imgs, source_dataset.labels):
            label = int(label)
            if label in selected and len(selected[label]) < shots:
                selected[label].append(path)
        missing = [label for label, paths in selected.items() if not paths]
        if missing:
            raise ValueError(f'FPL has no source support for classes {missing}')
        class_patches = {}
        batch_size = int(self.fpl_cfg.batch_size)
        patch_count = int(self.fpl_cfg.patches_per_image)
        for label, paths in selected.items():
            parts = []
            for start in range(0, len(paths), batch_size):
                images = torch.stack([source_dataset.load_image(path, transform)
                                      for path in paths[start:start + batch_size]]).to(self.device)
                _, patches = visual_features_with_patches(self.backbone, images, patch_count)
                parts.append(patches.flatten(0, 1))
            class_patches[label] = torch.cat(parts)
        self.fpl_bank = FeatureProjectionBank(float(self.fpl_cfg.ridge)).fit(class_patches)
        self.info.logger.info(f'FPL bank: {len(class_patches)} source classes, '
                              f'{shots} images/class at most, {patch_count} patches/image')

    def target_text_forward(self, source_features=None):
        if self.TASC.get('search_mode', 'greedy') != 'continuous':
            return self.text_forward(self.discovered_classnames)
        if source_features is None:
            source_features = self.text_forward(self.source_classnames)
        shared = source_features[self.continuous_source_indices]
        unknown = encode_cluster_tokens(self, self.continuous_cluster_tokens)
        return torch.cat((shared, unknown))

    @torch.no_grad()
    def estimate_tes_shared_source(self, visual, source_features, noun_features):
        """Estimate the Stage-0 shared mask from CLIP alone, before TES exists."""
        cfg = self.method_args.TASC
        args = self.method_args
        names = self.classnames_split['source']
        _, target_centers, _ = discover_manifold_nouns(
            visual, visual, names, noun_features, self.nouns_np, cfg.manifold_search,
            args.loss_t_im_div)
        keep, _, _ = select_tasc_source_centers(
            visual, torch.cat((source_features, target_centers)), len(names),
            {'loss_t_im_ent': args.loss_t_im_ent, 'loss_t_im_div': args.loss_t_im_div},
            args.metric_temp, args.ent_temp, args.ent_thr,
            max_passes=max(0, cfg.n_inner - args.n_keep_status))
        return keep[:len(names)]

    def before_training(self):
        super().before_training()

        self.lambda_dict = {
            'loss_s_ce': self.loss_s_ce,
            'loss_t_im_ent': self.loss_t_im_ent,
            'loss_t_im_div': self.loss_t_im_div,
        }

        ## Discovery the classname
        self.source_classnames = self.classnames_split['source']
        self.discovered_classnames, self.num_clusters, self.estimated_shared =\
                                                    self.discrete_optimization()
        self.tes_aux_cfg = self.method_args.get('TESAux', {})
        self.tes_aux_enabled = bool(self.tes_aux_cfg.get('enabled', False))
        self.tes_cico_cfg = self.method_args.get('TESCICO', {})
        self.tes_cico_enabled = bool(self.tes_cico_cfg.get('enabled', False))
        if self.tes_cico_enabled:
            if not self.tes_manifold_pseudo.numel() or self.tes_aux_enabled:
                raise ValueError('TESCICO requires manifold search and mutually exclusive TESAux')
            if float(self.tes_cico_cfg.temperature) <= 0:
                raise ValueError('TESCICO.temperature must be positive')
        if self.tes_aux_enabled:
            load_teacher_cache(self, self.tes_aux_cfg)
        initialize_pair_audit(self)


    def discrete_optimization(self):

        self.info.logger.info(f"Starting Discrete Optimization")
        precomputed = self.TASC.get('precomputed_classnames')
        if precomputed:
            path = Path(precomputed)
            metadata = json.loads(Path(str(path) + '.json').read_text())
            if metadata['task'] != self.info.task or metadata['dataset'] != self.info.dataset_name:
                raise ValueError('Fixed WordNet cache belongs to another transfer direction')
            names = np.asarray([line.strip() for line in path.read_text().splitlines() if line.strip()])
            count, shared = int(metadata['num_clusters']), int(metadata['estimated_shared'])
            if len(names) != count or not 0 < shared < count or len(set(names)) != count:
                raise ValueError('Invalid fixed WordNet cache metadata')
            Path(self.info.log_dir, 'target_classnames.txt').write_text('\n'.join(names))
            Path(self.info.log_dir, 'target_classnames.txt.json').write_text(json.dumps(metadata, indent=2))
            self.info.logger.info('Fixed WordNet vocabulary: %s, K=%d, estimated shared=%d', path, count, shared)
            return names, count, shared
        
        # hyper-parameters
        num_clusters_dict = self.TASC.num_clusters_dict
        K_0 = num_clusters_dict[self.info.dataset_name]
        n_inner = self.TASC.n_inner
        K_s = 100 if self.info.dataset_name == 'domainnet' else self.TASC.K_s

        print(f"initial num_clusters = {K_0}")

        ## extract target features
        # gt labels are only used to evaluate the performance of TASC
        self.info.logger.info(f"extract target features")
        target_features, target_gt_labels = \
                                    self.init_memory(self.loaders['test'][0])

        ## get features of source classnames
        self.info.logger.info(f"get features of source classnames")
        source_text_features = \
                        self.embed_classnames(self.classnames_split['source'],
                                            need_token=False,)

        if self.TASC.get('search_mode', 'greedy') == 'continuous':
            checkpoint = getattr(self, 'tes_checkpoint', None)
            if checkpoint is None:
                checkpoint = self.method_args.get('TES', {}).get('checkpoint')
            if checkpoint is None:
                raise ValueError('Continuous TES requires a trained TES checkpoint')
            pseudo_text_features, tes_state = load_tes_features(
                self, checkpoint, target_features,
                batch_size=self.TASC.continuous_search.get('feature_batch_size', 128))
            names, centers, source_indices, tokens = build_continuous_centers(
                self, target_features, source_text_features, self.classnames_split['source'],
                pseudo_text_features, tes_state, self.TASC.continuous_search,
                K_0, self.info.log_dir)
            self.continuous_source_indices = source_indices.detach()
            self.continuous_cluster_tokens = tokens.detach()
            self.nouns_iter = np.asarray(names, dtype=object)
            self.S_iter = centers
            self.r_iter = torch.ones(len(names), dtype=torch.bool, device=centers.device)
            self.num_clusters = len(names)
            self.estimated_shared = len(source_indices)
            return self._finish_discrete_optimization(target_features, target_gt_labels)

        ## get features of all nouns in WordNet
        all_nouns_features = self.get_all_nouns_features()
        if self.info.dataset_name == 'domainnet':
            # DomainNet's target category names are unavailable in the dataset list.
            self.classnames_split['target'] = ['none']
            self.classnames_split['target_private'] = ['none']

        if self.TASC.get('search_mode', 'greedy') == 'manifold':
            checkpoint = (getattr(self, 'tes_checkpoint', None)
                          or self.method_args.get('TES', {}).get('checkpoint'))
            if checkpoint is None:
                raise ValueError('Manifold search requires a trained manifold TES checkpoint')
            cfg = self.TASC.manifold_search
            pseudo, state = load_tes_features(self, checkpoint, target_features,
                                              batch_size=cfg.feature_batch_size)
            if state.get('prompt_prefix') is None:
                raise ValueError('Train an anchored TES projector before running manifold search')
            source_names = self.classnames_split['source']
            target_names, target_centers, report = discover_manifold_nouns(
                target_features, pseudo, source_names, all_nouns_features,
                self.nouns_np, cfg, self.loss_t_im_div)
            self.S_iter = torch.cat((source_text_features, target_centers))
            self.nouns_iter = np.asarray([*source_names, *target_names], dtype=object)
            self.r_iter, source_decisions, passes = select_tasc_source_centers(
                target_features, self.S_iter, len(source_names), self.lambda_dict,
                self.metric_temp, self.ent_temp, self.ent_thr,
                max_passes=max(0, n_inner - self.n_keep_status))
            self.estimated_shared = int(self.r_iter[:len(source_names)].sum())
            self.num_clusters = int(self.r_iter.sum())
            report.update(method='manifold_csls_gated_im_with_tasc_source',
                          target_images=len(target_features), estimated_shared=self.estimated_shared,
                          num_clusters=self.num_clusters, num_target_nouns=len(target_names),
                          source_passes=passes, source_decisions=[
                              {'name': name, **decision, 'retained': retained}
                              for name, decision, retained in zip(source_names, source_decisions,
                                                                  self.r_iter[:len(source_names)].tolist())],
                          selected_names=self.nouns_iter[self.r_iter.cpu().numpy()].tolist(),
                          configuration=dict(cfg))
            if self.info.conf.control.get('search_only', False):
                assignments = (target_features @ self.S_iter[self.r_iter].T).argmax(1)
                metrics = cluster_metrics(assignments, gt_labels=target_gt_labels)
                report['matched_ami'] = float(metrics['AMI'] * 100)
            Path(self.info.log_dir, 'tes_manifold_search.json').write_text(json.dumps(report, indent=2))
            self.info.logger.info('Manifold search: K=%d, estimated shared=%d',
                                  self.num_clusters, self.estimated_shared)
            if self.method_args.get('TESCICO', {}).get('enabled', False):
                paths = list(self.datasets['test'][0].imgs)
                if paths != list(self.datasets['train'][1].imgs):
                    raise ValueError('TESCICO teacher cache and training image order differ')
                self.tes_manifold_pseudo = pseudo.detach()
                torch.save({'pseudo_features': pseudo.cpu(), 'image_paths': paths,
                            'tes_checkpoint': str(checkpoint)},
                           Path(self.info.log_dir, 'tes_manifold_pseudo.pt'))
            return self._finish_discrete_optimization(target_features, target_gt_labels)

        if self.TASC.get('search_mode', 'greedy') == 'tes':
            checkpoint = getattr(self, 'tes_checkpoint', None)
            if checkpoint is None:
                checkpoint = self.method_args.get('TES', {}).get('checkpoint')
            if checkpoint is None:
                raise ValueError("TASC TES search requires TES.enabled or TES.checkpoint")
            pseudo_text_features, tes_state = load_tes_features(
                self, checkpoint, target_features,
                batch_size=self.TASC.tes_search.feature_batch_size)
            (self.nouns_iter, self.S_iter, self.r_iter,
             self.num_clusters, self.estimated_shared) = run_tes_semantic_search(
                target_features, pseudo_text_features,
                source_text_features, self.classnames_split['source'],
                all_nouns_features, self.nouns_np,
                self.TASC.tes_search, self.lambda_dict,
                metric_temp=self.metric_temp, log_dir=self.info.log_dir,
                source_transferability=tes_state['class_weights'])
            return self._finish_discrete_optimization(target_features, target_gt_labels)

        tac_clusters = None
        if self.TASC.get('search_mode', 'greedy') == 'tac':
            cfg = self.TASC.tac_search
            source_names = self.classnames_split['source']
            all_nouns_features, self.nouns_np, tac_clusters = retrieve_tac_nouns(
                target_features, all_nouns_features, self.nouns_np, source_names,
                cluster_count=int(cfg.get('visual_clusters', K_0)),
                top_per_cluster=int(cfg.nouns_per_cluster), seed=int(cfg.seed),
                n_init=int(cfg.get('kmeans_restarts', 10)))
            K_0 = min(K_0, len(source_names) + len(self.nouns_np))
            self.info.logger.info('TAC recall: %d visual clusters, %d distinct candidate nouns',
                                  len(tac_clusters), len(self.nouns_np))

        ## Select better nouns by Greedy Search
        print(f"inner: {n_inner}, K_s: {K_s}")
        ## Execute the greedy search
        (self.nouns_iter, self.S_iter, self.r_iter, 
        self.num_clusters, self.estimated_shared) = \
            greedy_search(self.info,
                          target_features, 
                          all_nouns_features, 
                          self.nouns_np, 
                          K_0,
                          gt_labels=target_gt_labels,
                          n_inner=n_inner,
                          K_s=K_s,
                          W_src=source_text_features,
                          W_src_classnames=\
                                np.char.array(self.classnames_split['source']),
                          metric_temp=self.metric_temp,
                          ent_temp=self.ent_temp,
                          ent_thr=self.ent_thr,
                          K_beam=self.TASC.K_beam,
                          lambda_dict=self.lambda_dict,
                          n_keep_status=self.n_keep_status,
                          distinct_target_nouns=tac_clusters is not None)
        if tac_clusters is not None:
            names = self.nouns_iter[self.r_iter.cpu().numpy()].tolist()
            predictions = (target_features @ self.S_iter[self.r_iter].T).argmax(1)
            scores = cluster_metrics(predictions, gt_labels=target_gt_labels)
            report = {'method': 'tac_retrieval_tasc_selection', 'visual_clusters': tac_clusters,
                      'candidate_count': len(self.nouns_np), 'initial_center_count': K_0,
                      'num_clusters': self.num_clusters, 'estimated_shared': self.estimated_shared,
                      'selected_names': names, 'matched_ami': float(scores['AMI'] * 100)}
            Path(self.info.log_dir, 'tac_search.json').write_text(json.dumps(report, indent=2))
        return self._finish_discrete_optimization(target_features, target_gt_labels)


    def _finish_discrete_optimization(self, target_features, target_gt_labels):
        nouns_matched, nouns_features_matched = \
            self.nouns_iter[self.r_iter.cpu().numpy()], self.S_iter[self.r_iter]

        ## Evaluation
        # evalute matched nouns
        print(f"Matched performance:")
        logits = target_features @ nouns_features_matched.T
        clu_pred = torch.max(logits, dim=1)[1]
        cluster_metrics(clu_pred, 
                        target_features=None, 
                        gt_labels=target_gt_labels, 
                        verbose=True)
        print("")
        self.info.logger.info("semantic-center search, done")
        self.to(self.device)
        # evaluate gt classnames
        self.info.logger.info(f"evaluate gt classnames")
        self.info.logger.info(f"get features of ground truth classnames")
        gt_nouns_features = \
                        self.embed_classnames(self.classnames_split['target'],
                                              need_token=False)
        pred_from_gt_classname = \
                    torch.max(target_features @ gt_nouns_features.T, dim=1)[1]
        print(f"gt classnames: ", end='')
        cluster_metrics(pred_from_gt_classname, 
                        target_features=None, 
                        gt_labels=target_gt_labels, 
                        verbose=True,)
        cluster_acc(target_gt_labels.cpu().numpy(), 
                    pred_from_gt_classname.cpu().numpy(), 
                    verbose=True,)

        ## target classname
        save_path = osp.join(self.info.log_dir, "target_classnames.txt")
        with open(save_path, "w") as file:
            file.write("\n".join(list(nouns_matched)))
        self.info.logger.info(f"finished TASC algorithm")
        torch.cuda.empty_cache()

        return nouns_matched, self.num_clusters, self.estimated_shared


    def forward(self, batched_inputs):
        '''
        return: loss_dict
        '''
        loss_dict = {}
        audit_batch(self, batched_inputs)

        source_images = batched_inputs[0]['aug'][0].to(self.device)
        target_images = batched_inputs[1]['img'].to(self.device)

        # Text forward
        text_features = self.text_forward(self.source_classnames)
        text_features_target = self.target_text_forward(text_features)

        # Source forward
        source_feat = self.backbone(source_images)
        source_feat = source_feat / source_feat.norm(dim=-1, keepdim=True)
        source_logits = (source_feat @ text_features.T) / self.ce_prob_temp

        # Source Cross Entropy Loss
        source_labels = batched_inputs[0]['gt_label'].to(self.device)
        loss_s_ce = F.cross_entropy(source_logits, 
                                    source_labels, 
                                    label_smoothing=0.1)
        loss_dict['loss_s_ce'] = loss_s_ce

        # Target forward
        target_feat = self.backbone(target_images)
        target_feat = target_feat / target_feat.norm(dim=-1, keepdim=True)
        cluster_logits = (target_feat @ text_features_target.T)
        cluster_logits /= self.ce_prob_temp
        loss_t_im_ent, loss_t_im_div = shot_im_loss(cluster_logits)
        loss_dict["loss_t_im_ent"] = loss_t_im_ent
        loss_dict["loss_t_im_div"] = loss_t_im_div

        for _, key in enumerate(loss_dict):
            loss_dict[key] *= self.lambda_dict[key]

        if self.tes_aux_enabled:
            weight = warmup_weight(self.iter_num, float(self.tes_aux_cfg.weight),
                                   int(self.tes_aux_cfg.warmup_iterations))
            if weight:
                strong = batched_inputs[1]['aug'][0].to(self.device)
                student_strong = self.backbone(strong)
                indices = batched_inputs[1]['data_info']['image_ind'].to(self.device)
                teacher = self.tes_aux_probabilities[indices]
                loss_dict['loss_t_tes_aux'] = weight * fixed_teacher_kl(
                    student_strong, self.tes_aux_anchors, teacher, float(self.tes_aux_cfg.temperature))
            else:
                loss_dict['loss_t_tes_aux'] = target_feat.sum() * 0

        if self.tes_cico_enabled:
            cfg = self.tes_cico_cfg
            weight = warmup_weight(self.iter_num, float(cfg.weight), int(cfg.warmup_iterations))
            if weight:
                indices = batched_inputs[1]['data_info']['image_ind'].to(self.device)
                teacher = self.tes_manifold_pseudo[indices]
                loss_dict['loss_t_tes_cico'] = weight * cross_modal_kl(
                    target_feat, teacher, text_features_target, float(cfg.temperature),
                    standardize=bool(cfg.get('standardize_logits', True)))
            else:
                loss_dict['loss_t_tes_cico'] = target_feat.sum() * 0

        return loss_dict


    def init_text_embeddings(self,):
        self.before_testing()

        self.text_features = \
            self.embed_classnames(self.classnames_split['source'], 
                                  need_token=False)
        if self.TASC.get('search_mode', 'greedy') == 'continuous':
            self.text_features_target = self.target_text_forward(self.text_features)
        else:
            self.text_features_target = self.embed_classnames(
                self.discovered_classnames, need_token=False)
        self.n_templates = len(self.templates)

        # relations between source classnames and target classnames
        self.info.logger.info(f"extract relations between source classnames "
                              f"and target classnames")
        t2s_logits = self.text_features_target @ \
                                    self.text_features.T / self.text_temp
        s2t_logits = self.text_features @ \
                                    self.text_features_target.T / self.text_temp
        self.t2s_prob = F.softmax(t2s_logits, dim=1)
        self.s2t_prob = F.softmax(s2t_logits, dim=1)
        self.t2s_ent = (-self.t2s_prob*self.t2s_prob.log()).sum(dim=1).squeeze()
        self.t2s_ent /= log(self.t2s_prob.size(1))
        self.s2t_ent = (-self.s2t_prob*self.s2t_prob.log()).sum(dim=1).squeeze()
        self.s2t_ent /= max(log(self.s2t_prob.size(1)), 1e-12)

        torch.cuda.empty_cache()


    def get_unknown_scores(self, logits, logits_cluster, s2t_ent, t2s_ent):
        unknown_scores_dict = {}
        unknown_scores_dict['MS-s'] = -torch.max(logits, dim=1)[0]
        unknown_scores_dict['MS-t'] = torch.max(logits_cluster, dim=1)[0]
        unknown_scores_dict['MS-s-w/ent'] = \
                        -torch.max(logits*(1 - s2t_ent).unsqueeze(0), dim=1)[0]
        unknown_scores_dict['MS-t-w/ent'] = \
                        torch.max(logits_cluster*t2s_ent.unsqueeze(0), dim=1)[0]
        unknown_scores_dict['UniMS'] = \
                    torch.max(logits_cluster*t2s_ent.unsqueeze(0), dim=1)[0] - \
                    torch.max(logits*(1 - s2t_ent).unsqueeze(0), dim=1)[0]
        
        return list(unknown_scores_dict.keys()), unknown_scores_dict


    @torch.no_grad()
    def predict(self, batched_input, feat_only=False):
        
        results = {}
        images = batched_input['img'].to(self.device)
        indexs = batched_input['data_info']['image_ind'].to(self.device)
        images = images if images.ndim == 4 else images.unsqueeze(0)
        if self.fpl_enabled and not feat_only:
            if self.fpl_bank is None:
                raise RuntimeError('FPL bank must be built before prediction')
            feat, patches = visual_features_with_patches(
                self.backbone, images, int(self.fpl_cfg.patches_per_image))
        else:
            feat = self.backbone(images)
            feat = feat / feat.norm(dim=-1, keepdim=True)

        if feat_only == True:
            results['feat'] = feat
            results['indexs'] = indexs
            return results
        
        if self.test_flag == False:
            self.init_text_embeddings()
            self.test_flag = True

        logits = feat @ self.text_features.T / self.ce_prob_temp
        logits_cluster = feat @ self.text_features_target.T / self.ce_prob_temp

        # The original source/target logits still calibrate UniMS. FPL only
        # adds spatial evidence to the known-class decision.
        unims_source_logits = logits
        if self.fpl_enabled:
            projection_scores = self.fpl_bank.score(patches, logits.shape[1])
            projection_log_probs = F.log_softmax(
                projection_scores / float(self.fpl_cfg.temperature), dim=-1)
            logits = logits + float(self.fpl_cfg.fusion_weight) * projection_log_probs

        _, predict_labels = torch.max(logits, -1)
        _, predict_labels_cluster = torch.max(logits_cluster, -1)
        predict_labels_without_unknown = copy.deepcopy(predict_labels)

        _, unknown_score_dict = self.get_unknown_scores(unims_source_logits,
                                                        logits_cluster, 
                                                        self.s2t_ent, 
                                                        self.t2s_ent)

        results['gt_labels'] = batched_input['gt_label']
        results['feat'] = feat
        results['predict_labels'] = predict_labels
        results['predict_labels_cluster'] = predict_labels_cluster
        results['logits'] = logits
        results['logits_cluster'] = logits_cluster
        results['predict_labels_without_unknown'] = predict_labels_without_unknown
        results['known_scores'] = -unknown_score_dict['UniMS']
        results['indexs'] = indexs

        for key in unknown_score_dict.keys():
            results[f'unknown_scores_{key}'] = unknown_score_dict[key]

        return results



def greedy_search(info: BasicInfo,
                  image_features,
                  nouns_features,
                  nouns,
                  K_0,
                  *,
                  gt_labels=None,
                  n_inner=3,
                  K_s=1000,
                  W_src=None,
                  W_src_classnames=None,
                  metric_temp=0.01,
                  ent_temp=0.01,
                  ent_thr=None,
                  K_beam=10,
                  lambda_dict=None,
                  n_keep_status=5,
                  distinct_target_nouns=False,
                  ):

    num_samples, feat_dim = image_features.size()
    device = image_features.device
    assert len(W_src) == len(W_src_classnames)
    assert len(W_src) <= K_0

    num_nouns = nouns_features.size(0)
    num_src_names = W_src.size(0)

    ######   Greedy Search   ######
    S_iter = torch.empty(K_beam, K_0, feat_dim).to(device)
    r_iter = torch.empty(K_beam, K_0, dtype=bool).to(device)
    nouns_iter = np.empty((K_beam, K_0), dtype=nouns.dtype)

    rand_indices = torch.randperm(num_samples)
    rand_indices = rand_indices[:min(5000, num_samples)]
    image_features_p = image_features[rand_indices]
    gt_labels_p = gt_labels[rand_indices]

    ## Initializations
    for b in range(K_beam):
        rand_index = torch.randperm(num_nouns)[:K_0 - num_src_names].to(device)
        S_iter[b] = torch.cat([W_src, nouns_features[rand_index]])
        r_iter[b] = torch.ones(K_0) > 0
        nouns_iter[b] = np.concatenate([W_src_classnames, \
                                        nouns[rand_index.cpu().numpy()]])
        # If r_i = 1, $s′_i$ is retained; if ri = 0, s′_i is discarded.

    ###  Inner Iteration  ###
    for inner in range(n_inner):

        if inner < n_keep_status:
            keep_status = True
        else:
            keep_status = False

        ## Go through all the candidates once
        for i in range(K_0):

            # Speed up by sampling
            rand_indices = torch.randperm(num_samples)
            rand_indices = rand_indices[:min(5000, num_samples)]
            image_features_p = image_features[rand_indices]
            gt_labels_p = gt_labels[rand_indices]

            if i < num_src_names:
                results_features = W_src[i:i+1].unsqueeze(0).repeat(K_beam, 1, 1)  # K_beam x n_candidates x D
                results_nouns = np.expand_dims(W_src_classnames[i:i+1], axis=0).repeat(K_beam, 0)  # K_beam x n_candidates
            else:
                results_features = []
                results_nouns = [] 
                for b in range(K_beam):
                    if distinct_target_nouns:
                        # The current word is evaluated separately below. Reserve other
                        # slots' words even if inactive, so reactivation keeps names unique.
                        free = np.flatnonzero(~np.isin(nouns, nouns_iter[b, num_src_names:]))
                        chosen = torch.randperm(len(free))[:K_s].numpy()
                        ind_results = torch.as_tensor(free[chosen], device=device)
                    else:
                        ind_results = torch.randperm(num_nouns).to(device)[:K_s]
                    _results_features = nouns_features[ind_results]
                    _results_nouns = nouns[ind_results.cpu().numpy()]
                    _results_features = torch.cat((S_iter[b, i:i+1, :], _results_features))  # K_beam x n_candidates x D
                    _results_nouns = np.concatenate((nouns_iter[b, i:i+1], _results_nouns))  # K_beam x n_candidates
                    results_features.append(_results_features)
                    results_nouns.append(_results_nouns)
                results_features = torch.stack(results_features)
                results_nouns = np.stack(results_nouns)

            n_cand = results_nouns.shape[1]

            ## Evaluate the performance of all candidates.
            S_iter_temp = S_iter.unsqueeze(1).repeat(1, n_cand, 1, 1)  # K_beam x n_candidates x K_0 x D
            S_iter_temp[:, :, i, :] = results_features
            r_iter[:, i] = True | r_iter[:, i]
            M_beam_k = []
            for S_iter_b, r_iter_b in zip(S_iter_temp, r_iter):
                M_k = Metric(S_iter_b, r_iter_b, image_features_p, lambda_dict, ce_prob_temp=metric_temp)
                M_beam_k.append(M_k)
            M_beam_k = torch.stack(M_beam_k)  # K_beam x n_candidates
            
            ## Evaluate the performance when s′_i is discarded.
            r_iter[:, i] = False & r_iter[:, i]  # -> discarded
            M_beam_dis = []
            for S_iter_b, r_iter_b in zip(S_iter, r_iter):
                M_dis = Metric(S_iter_b, r_iter_b, image_features_p, lambda_dict, ce_prob_temp=metric_temp)
                M_beam_dis.append(M_dis)
            M_beam_dis = torch.stack(M_beam_dis)  # (K_beam, )

            if ent_thr is not None and i < num_src_names:
                r_iter[:, i] = True | r_iter[:, i]
                for b in range(K_beam):
                    prototypes = get_prototypes(image_features_p, S_iter[b][r_iter[b]].unsqueeze(0)).squeeze(0)
                    ent_best = get_entropy(S_iter[b, i:i+1, :], prototypes, temp=ent_temp).squeeze()
                    if ent_best < ent_thr:
                        M_beam_dis[b] -= 1e5

            # top K_beam
            if not keep_status:
                M_beam = torch.cat((M_beam_k, M_beam_dis), dim=1)
                M_beam_best, k_beam_best = torch.topk(M_beam.flatten(), k=K_beam)
                k_beam_best = unravel_indices(k_beam_best, M_beam.shape)
            else:
                M_beam_best, k_beam_best = torch.topk(M_beam_k, k=1, dim=1)
                M_beam_best = M_beam_best.squeeze(1)
                k_beam_best = torch.stack([torch.arange(K_beam).to(device), k_beam_best.squeeze(1)], dim=1)
            
            # top K_beam without M_beam_dis
            _, k_beam_best_wo_dis = torch.topk(M_beam_k, k=1, dim=1)

            ## Update
            new_S_iter = torch.empty_like(S_iter)
            new_r_iter = torch.empty_like(r_iter)
            new_nouns_iter = np.empty_like(nouns_iter)
            for b in range(K_beam):
                ind_beam, ind_cand = k_beam_best[b]
                ind_beam, ind_cand = int(ind_beam), int(ind_cand)
                new_S_iter[b] = S_iter[ind_beam]
                new_nouns_iter[b] = nouns_iter[ind_beam]
                new_r_iter[b] = r_iter[ind_beam]
                if ind_cand < n_cand:  # not discarded
                    new_S_iter[b, i] = results_features[ind_beam, ind_cand]
                    new_nouns_iter[b, i] = results_nouns[ind_beam, ind_cand]
                    new_r_iter[b, i] = True
                else:  # if discarded, choose the best one in M_beam_k[b]
                    new_S_iter[b, i] = results_features[ind_beam, int(k_beam_best_wo_dis[ind_beam])]
                    new_nouns_iter[b, i] = results_nouns[ind_beam, int(k_beam_best_wo_dis[ind_beam])]
                    new_r_iter[b, i] = False

            S_iter = new_S_iter
            r_iter = new_r_iter
            nouns_iter = new_nouns_iter
            K = (1*r_iter).sum(dim=1)

            k_beam_best_str = ''
            for b in range(K_beam):
                k_beam_best_str += f"({int(k_beam_best[b, 0])}, {int(k_beam_best[b, 1])}), "
            print(f"cluster {i:>3}, n: {results_nouns.shape}, k_best: " + k_beam_best_str + f"K: {int(K)}, M: {M_beam_best.squeeze():0.6f}, ent_best: {ent_best<ent_thr}")
            torch.cuda.empty_cache()


        ## Evaluation
        logits = image_features_p @ S_iter[0][r_iter[0]].T
        clu_pred = torch.max(logits, dim=1)[1]
        cluster_metrics(clu_pred, target_features=None, gt_labels=gt_labels_p, verbose=True)

        print(f"inner: {inner}, K: {int(K[0])}\n")
        
    S_iter = S_iter[0]
    r_iter = r_iter[0]
    nouns_iter = nouns_iter[0]
    K = int((1*r_iter).sum())

    estimated_shared = torch.nonzero(r_iter[:num_src_names]).size(0)
    print(f"finally, K: {K}, shared-fp: {(1*~r_iter[:info.shared]).sum()}/{info.shared}, private-fn: {torch.nonzero(r_iter[info.shared:info.num_classes]).size(0)}/{info.source_private}")
    print(f"greedy search, done!\n")

    return nouns_iter, S_iter, r_iter, K, estimated_shared


@torch.no_grad()
def select_tasc_source_centers(visual, centers, source_count, loss_weights,
                               metric_temp, ent_temp, ent_thr, max_passes):
    """Apply original TASC's source-slot decisions with TES nouns held fixed."""
    active = torch.ones(len(centers), dtype=torch.bool, device=centers.device)
    decisions = [{} for _ in range(source_count)]
    passes = 0
    for _ in range(max_passes):
        previous = active.clone()
        passes += 1
        for i in range(source_count):
            images = visual
            if len(visual) > 5000:
                images = visual[torch.randperm(len(visual), device=visual.device)[:5000]]
            active[i] = True
            keep_score = Metric(centers, active, images, loss_weights, ce_prob_temp=metric_temp).item()
            prototypes = get_prototypes(images, centers[active].unsqueeze(0)).squeeze(0)
            entropy = None
            if ent_thr is not None and len(prototypes) > 1:
                entropy = get_entropy(centers[i:i + 1], prototypes, temp=ent_temp).item()
            protected = entropy is not None and entropy < ent_thr

            active[i] = False
            drop_score = Metric(centers, active, images, loss_weights, ce_prob_temp=metric_temp).item()
            active[i] = protected or keep_score >= drop_score
            decisions[i] = {'prototype_entropy': entropy, 'entropy_protected': protected,
                            'keep_im_score': keep_score, 'drop_im_score': drop_score}
        if torch.equal(active, previous) and len(visual) <= 5000:
            break
    return active, decisions, passes


def Metric(S_iter, r_iter, image_features, lambda_dict, ce_prob_temp=0.01):

    loss_dict = {}

    S_iter = S_iter.unsqueeze(0) if S_iter.ndim != 3 else S_iter
    assert S_iter.ndim == 3
    assert r_iter.ndim == 1

    logits = (image_features @ S_iter[:, r_iter, :].mT) / ce_prob_temp  # K_s x N x K

    loss_t_im_ent, loss_t_im_div = shot_im_loss(logits, normalized=True)
    loss_dict["loss_t_im_ent"] = loss_t_im_ent
    loss_dict["loss_t_im_div"] = loss_t_im_div

    score = 0
    for _, key in enumerate(loss_dict):
        loss_dict[key] *= lambda_dict[key]
        score += loss_dict[key]

    return -score


def shot_im_loss(logits, normalized=False):

    probs = F.softmax(logits, dim=-1)
    mprobs = probs.mean(dim=-2, keepdim=True)
    multi = 1 / log(probs.size(-1)) if normalized else 1
    entropy = -(probs * (probs + 1e-5).log()).sum(dim=-1) * multi
    mentropy = -(mprobs * (mprobs + 1e-5).log()).sum(dim=-1) * multi

    entropy = entropy.mean(dim=-1)
    mentropy = mentropy.squeeze(-1)

    return entropy, -mentropy

