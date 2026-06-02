\# Project Context



本项目是 MEGDTA 改进版，当前主线目录为：



MEGDTA-MS-SGProtein-CrossFeature-FunctionalGroup



默认使用简体中文回答。



\## 当前主线



当前主线模型为：



MS-SGProtein + CrossFeature + FunctionalGroup(alpha=0.50)



当前主模型名：



DTIProtGraphChemGraphECFP



\## 当前最好结果



Davis fold0 上：



\- 当前主线：CI=0.918，MSE=0.191

\- 当前主线 + Label-neighbor Mixup：CI=0.917，MSE=0.188，best epoch=390



如果以 CI 为主，保留当前主线。

如果以 MSE 为主，优先检查当前主线 + Label-neighbor Mixup。



\## 模型结构注意事项



药物端：



\- Molecular graph → FE-GNN → drug graph feature

\- ECFP / Morgan fingerprint + FunctionalGroup prior → FG-enhanced fingerprint

\- FunctionalGroup 不是独立第三路分支，而是注入 ECFP

\- H\_graph + H\_fg-fp → CrossFeatureDrugFusion



蛋白端：



\- Protein sequence tokens

\- Precomputed ESM-2 feature

\- Protein graph feature

\- 三者进入 MSSGProteinEncoder

\- 最终蛋白表示为 protein graph feature 和 MS-SGProtein feature 的 concat



融合端：



\- InteractiveMultiHeadAttention

\- Drug representation 作为 Query

\- Protein representation 作为 Key/Value

\- 这是全局向量级 attention，不是 atom-residue 局部 attention



训练目标：



\- 当前主线默认使用 MSELoss

\- 不要默认加入 MixedLoss、RankingLoss，除非用户明确要求



\## 工作规则



1\. 修改代码前先说明要改哪些文件。

2\. 不要随便删除原始实验代码。

3\. 新实验必须保留日志。

4\. 每次实验要记录 CI、MSE、RM2、best epoch。

5\. 优先帮助我复现当前最好结果，再做新模块改动。

6\. 不要把 FunctionalGroup 改成独立第三路输入，除非我明确要求。

