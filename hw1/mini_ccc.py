"""Custom Dataset Builder for Common Crawl."""
import datasets
from homework import replace_pii, clean_text, html_to_text, heuristic_quality_filter
from utils import  read_warc_file
from typing import List, Iterator, Tuple, Dict, Any

logger = datasets.logging.get_logger(__name__)

_DESCRIPTION = ""
_DATA_URL = "https://data.commoncrawl.org/crawl-data/CC-MAIN-2018-17/segments/1524125937193.1/warc/CC-MAIN-20180420081400-20180420101400-00000.warc.gz" 
 
class MiniCleanedCommonCrawl(datasets.GeneratorBasedBuilder):
    def _info(self) -> datasets.DatasetInfo:
        """
        Should return a DatasetInfo object describing <string> type values for a url and it's corresponding text.
        """
        return datasets.DatasetInfo(description=_DESCRIPTION, homepage=_DATA_URL, 
                                    features=datasets.Features({
                                        "url":datasets.Value("string"),
                                        "text":datasets.Value("string"),
                                    }))

    def _split_generators(self, dl_manager: datasets.DownloadManager) -> List[datasets.SplitGenerator]:
        """
        Should return a SplitGenerator object which downloads your data and creates train and validation splits.
        """
        filepath = dl_manager.download_and_extract(_DATA_URL)
        if isinstance(filepath, str):
            filepath = [filepath]
        return datasets.SplitGenerator(name=datasets.Split.TRAIN, gen_kwargs={
                "filepaths":filepath}),
    
    def _generate_examples(self, filepaths: List[str]) -> Iterator[Tuple[Any, Dict[str, str]]]:
        """
        Streams raw data from the downloaded file and yields tuples consisting of a unique ID and the url/cleaned text.
        Should call the functions you defined in homework.py. 
        """
        id = 0
        for file in filepaths:
            for url, html_text in read_warc_file(file):
                final_text = replace_pii(clean_text(html_to_text(html_text)))
                if heuristic_quality_filter(final_text):
                    yield (id, {"url":url, "text":final_text})
                    id += 1
 
if __name__ == "__main__":   
    # Note: Calling load_dataset caches the processed dataset locally.
    # The default cache directory is ~/.cache/huggingface/datasets.
    # To force the dataset to be recreated, you should pass in the
    # additional argument download_mode=datasets.DownloadMode.REUSE_CACHE_IF_EXISTS
    dataset = datasets.load_dataset(
        "mini_ccc.py",
        "MiniCleanedCommonCrawl",
        trust_remote_code=True,
        split=datasets.Split.TRAIN,
        download_mode=datasets.DownloadMode.REUSE_CACHE_IF_EXISTS)
    
    # Iterate over the first 100 examples.
    for ex in dataset.take(100):
        print(ex["url"])
    # 共5756个, 3m56s