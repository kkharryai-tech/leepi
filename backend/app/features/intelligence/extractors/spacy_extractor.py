"""
spaCy-based entity extractor.

Fast, reliable NER fallback for when LLM is unavailable or fails.
Uses spaCy's pre-trained models for:
- Person names
- Organization names
- Locations (GPE, LOC)
- Dates
- Money amounts
"""

from typing import List, Optional
import re

from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.base import IEntityExtractor, ExtractedEntityData
from app.platform.logging import get_logger

logger = get_logger(__name__)


class SpacyEntityExtractor(IEntityExtractor):
    """spaCy-based entity extraction for reliable NER fallback."""

    # Map spaCy entity labels to our EntityType
    SPACY_TO_ENTITY_TYPE = {
        "PERSON": EntityType.PERSON,
        "ORG": EntityType.ORGANIZATION,
        "GPE": EntityType.LOCATION,  # Geopolitical entity (cities, countries)
        "LOC": EntityType.LOCATION,  # Non-GPE locations
        "DATE": EntityType.DATE,
        "MONEY": EntityType.MONEY,
        "PRODUCT": EntityType.PRODUCT,
        "EVENT": EntityType.EVENT,
        "LANGUAGE": EntityType.LANGUAGE,
        "QUANTITY": EntityType.QUANTITY,
    }

    SUPPORTED_TYPES = set(SPACY_TO_ENTITY_TYPE.values()) | {EntityType.ANIMAL, EntityType.PLANT}

    # Common animal names for reclassifying PERSON/ORG → ANIMAL
    # Sources: borlaym/animals.json + taxonomic groups + plurals
    ANIMAL_NAMES: frozenset = frozenset({
        # Common animals (A-Z)
        "aardvark", "albatross", "alligator", "alpaca", "ant", "anteater",
        "antelope", "ape", "armadillo", "baboon", "badger", "barracuda",
        "bat", "bear", "beaver", "bee", "bird", "bison", "boar", "buffalo",
        "butterfly", "camel", "capybara", "caribou", "cat", "caterpillar",
        "cattle", "chameleon", "cheetah", "chicken", "chimpanzee", "chinchilla",
        "chipmunk", "clam", "cobra", "cockroach", "cod", "condor", "cormorant",
        "cougar", "cow", "coyote", "crab", "crane", "cricket", "crocodile",
        "crow", "cuttlefish", "deer", "dingo", "dog", "dolphin", "donkey",
        "dove", "dragonfly", "duck", "dugong", "eagle", "echidna", "eel",
        "elephant", "elk", "emu", "falcon", "ferret", "finch", "fish",
        "flamingo", "fly", "fox", "frog", "gazelle", "gecko", "gerbil",
        "giraffe", "goat", "goose", "gopher", "gorilla", "grasshopper",
        "grouse", "guinea pig", "gull", "hamster", "hare", "hawk",
        "hedgehog", "heron", "herring", "hippopotamus", "hornet", "horse",
        "hummingbird", "hyena", "ibis", "iguana", "impala", "jackal",
        "jaguar", "jay", "jellyfish", "kangaroo", "kingfisher", "kiwi",
        "koala", "krill", "ladybug", "lemur", "leopard", "lion", "lizard",
        "llama", "lobster", "locust", "lynx", "macaw", "magpie", "manatee",
        "mandrill", "manta ray", "meerkat", "mink", "mole", "mongoose",
        "monkey", "moose", "mosquito", "moth", "mouse", "mule", "narwhal",
        "newt", "nightingale", "octopus", "opossum", "orangutan", "orca",
        "osprey", "ostrich", "otter", "owl", "ox", "oyster", "panda",
        "panther", "parrot", "partridge", "peacock", "pelican", "penguin",
        "pheasant", "pig", "pigeon", "platypus", "pony", "porcupine",
        "porpoise", "possum", "prawn", "puma", "quail", "rabbit", "raccoon",
        "ram", "rat", "raven", "reindeer", "rhinoceros", "robin",
        "rooster", "salamander", "salmon", "sardine", "scorpion",
        "sea lion", "sea urchin", "seahorse", "seal", "shark", "sheep",
        "shrimp", "skunk", "sloth", "snail", "snake", "sparrow", "spider",
        "squid", "squirrel", "starfish", "stingray", "stork", "sturgeon",
        "swan", "tapir", "termite", "tiger", "toad", "toucan", "trout",
        "tuna", "turkey", "turtle", "viper", "vulture", "wallaby", "walrus",
        "wasp", "weasel", "whale", "wolf", "wolverine", "wombat",
        "woodpecker", "worm", "yak", "zebra",
        # Plurals of commonly misclassified animals
        "whales", "dolphins", "seals", "porpoises", "sharks", "eagles",
        "wolves", "bears", "tigers", "lions", "elephants", "gorillas",
        "chimpanzees", "orangutans", "monkeys", "apes", "deer", "moose",
        "bison", "buffalo", "otters", "turtles", "tortoises", "snakes",
        "crocodiles", "alligators", "penguins", "flamingos", "owls",
        "hawks", "falcons", "crabs", "lobsters", "jellyfish", "octopuses",
        "squids", "starfish", "corals", "manatees", "dugongs", "walruses",
        # Taxonomic / group names (often misclassified as PERSON/ORG)
        "cetacean", "cetaceans", "mysticeti", "odontoceti",
        "pinniped", "pinnipeds", "sirenian", "sirenians",
        "chondrichthyes", "arthropod", "arthropods",
        "marsupial", "marsupials", "primate", "primates",
        "carnivore", "carnivores", "herbivore", "herbivores",
        "omnivore", "omnivores", "mammal", "mammals",
        "reptile", "reptiles", "amphibian", "amphibians",
        "invertebrate", "invertebrates", "vertebrate", "vertebrates",
        "crustacean", "crustaceans", "mollusk", "mollusks",
        "arachnid", "arachnids", "insect", "insects",
        "rodent", "rodents", "feline", "felines", "canine", "canines",
        "bovine", "bovines", "equine", "equines", "avian",
        # Marine-specific (common in ocean documents)
        "baleen whale", "baleen whales", "toothed whale", "toothed whales",
        "blue whale", "humpback whale", "sperm whale", "gray whale",
        "right whale", "fin whale", "minke whale", "bowhead whale",
        "killer whale", "beluga whale", "pilot whale",
        "bottlenose dolphin", "spinner dolphin", "river dolphin",
        "harbor seal", "elephant seal", "fur seal", "leopard seal",
        "sea turtle", "sea turtles", "green turtle", "leatherback turtle",
        "hammerhead shark", "great white shark", "whale shark", "tiger shark",
        "manta ray", "stingray", "coral", "sponge", "plankton",
        "zooplankton", "phytoplankton", "krill",
    })

    # Common plant names for reclassifying PERSON/ORG → PLANT
    # Sources: dariusk/corpora plants.json + common trees/crops
    PLANT_NAMES: frozenset = frozenset({
        # Common plants (A-Z)
        "acacia", "agave", "aloe", "amaranth", "anemone", "angelica",
        "anise", "arborvitae", "aster", "azalea", "bamboo", "basil",
        "begonia", "birch", "bluebell", "bonsai", "boxwood", "bougainvillea",
        "bromeliad", "buttercup", "cactus", "camellia", "cannabis",
        "carnation", "cedar", "chamomile", "cherry blossom", "chrysanthemum",
        "cilantro", "cinnamon", "clematis", "clover", "columbine",
        "coneflower", "coral bells", "cornflower", "cosmos", "crocus",
        "cypress", "daffodil", "dahlia", "daisy", "dandelion", "dill",
        "dogwood", "echinacea", "elderberry", "elm", "eucalyptus",
        "fern", "ficus", "fig", "fireweed", "flax", "forsythia",
        "foxglove", "freesia", "fuchsia", "gardenia", "geranium",
        "ginger", "ginkgo", "gladiolus", "goldenrod", "grape",
        "hawthorn", "heather", "hibiscus", "holly", "honeysuckle",
        "hosta", "hyacinth", "hydrangea", "iris", "ivy", "jasmine",
        "juniper", "kale", "kudzu", "lantana", "laurel", "lavender",
        "lemon balm", "lilac", "lily", "lotus", "lupine", "magnolia",
        "maidenhair", "mangrove", "maple", "marigold", "marjoram",
        "mint", "mistletoe", "moonflower", "morning glory", "moss",
        "myrtle", "narcissus", "nettle", "oak", "oleander", "olive",
        "orchid", "oregano", "palm", "pansy", "parsley", "passionflower",
        "peony", "periwinkle", "petunia", "pine", "plumeria", "poinsettia",
        "poppy", "primrose", "rafflesia", "redwood", "rhododendron",
        "rose", "rosemary", "rubber plant", "sage", "saguaro",
        "sequoia", "snapdragon", "snowdrop", "spruce", "sunflower",
        "sweet pea", "sycamore", "thyme", "tulip", "turmeric",
        "venus flytrap", "verbena", "violet", "wisteria", "yarrow",
        "yew", "yucca", "zinnia",
        # Trees
        "alder", "ash", "aspen", "baobab", "beech", "birch", "cedar",
        "cherry", "chestnut", "cypress", "ebony", "elm", "eucalyptus",
        "fir", "hemlock", "hickory", "larch", "mahogany", "maple",
        "oak", "palm", "pine", "poplar", "redwood", "sequoia",
        "spruce", "sycamore", "teak", "walnut", "willow", "yew",
        # Crops / agricultural
        "alfalfa", "barley", "buckwheat", "canola", "cassava", "chickpea",
        "cocoa", "coffee", "corn", "cotton", "flax", "hemp", "hops",
        "lentil", "millet", "oat", "quinoa", "rapeseed", "rice", "rye",
        "sorghum", "soybean", "sugarcane", "sunflower", "tea", "tobacco",
        "wheat",
        # Aquatic / marine plants
        "kelp", "seaweed", "seagrass", "algae", "duckweed", "water lily",
        "cattail", "reed", "bulrush", "eelgrass", "sargassum",
        # Botanical terms sometimes tagged as entities
        "fern", "moss", "lichen", "fungus", "fungi", "mushroom",
        "liverwort", "hornwort", "conifer", "conifers",
        "angiosperm", "angiosperms", "gymnosperm", "gymnosperms",
    })

    def __init__(self, model_name: str = "en_core_web_sm"):
        """
        Initialize the spaCy entity extractor.

        Args:
            model_name: spaCy model to use (default: en_core_web_sm, 13MB)
        """
        self._model_name = model_name
        self._nlp = None
        self._load_model()

    def _load_model(self):
        """Load spaCy model lazily."""
        try:
            import spacy
            self._nlp = spacy.load(self._model_name)
            logger.info(
                "spacy_model_loaded",
                model=self._model_name,
            )
        except ImportError:
            logger.warning(
                "spacy_not_installed",
                message="spaCy not installed. Install with: pip install spacy && python -m spacy download en_core_web_sm",
            )
            self._nlp = None
        except OSError:
            logger.warning(
                "spacy_model_not_found",
                model=self._model_name,
                message=f"Model {self._model_name} not found. Download with: python -m spacy download {self._model_name}",
            )
            self._nlp = None

    @property
    def extractor_type(self) -> str:
        return "spacy"

    def supports_entity_type(self, entity_type: EntityType) -> bool:
        """Check if this extractor supports the given entity type."""
        return entity_type in self.SUPPORTED_TYPES

    async def extract(
        self,
        text: str,
        entity_types: Optional[List[EntityType]] = None,
        include_context: bool = True,
        context_window: int = 50,
    ) -> List[ExtractedEntityData]:
        """
        Extract entities from text using spaCy NER.

        Args:
            text: The text to extract entities from
            entity_types: Specific entity types to extract (None = all)
            include_context: Whether to include surrounding context
            context_window: Characters of context around each entity

        Returns:
            List of extracted entity data
        """
        if not text:
            return []

        if not self._nlp:
            logger.warning("spacy_model_unavailable", message="spaCy model not loaded")
            return []

        # Determine which types to extract
        types_to_extract = entity_types or list(self.SUPPORTED_TYPES)
        types_set = set(types_to_extract)

        try:
            # Process text with spaCy
            doc = self._nlp(text)

            entities = []
            seen_values = set()  # Deduplicate by (type, value)

            for ent in doc.ents:
                # Map spaCy label to our EntityType
                entity_type = self.SPACY_TO_ENTITY_TYPE.get(ent.label_)
                if not entity_type or entity_type not in types_set:
                    continue

                value = ent.text.strip()
                if not value:
                    continue

                # Skip duplicates
                if (entity_type, value) in seen_values:
                    continue
                seen_values.add((entity_type, value))

                # Get positions
                start_pos = ent.start_char
                end_pos = ent.end_char

                # Get context
                context = None
                if include_context:
                    context_start = max(0, start_pos - context_window)
                    context_end = min(len(text), end_pos + context_window)
                    context = text[context_start:context_end].strip()

                # Normalize value
                normalized = self._normalize_value(entity_type, value)

                # Calculate confidence based on spaCy's entity type
                confidence = self._calculate_confidence(ent.label_)

                entities.append(ExtractedEntityData(
                    entity_type=entity_type,
                    value=value,
                    normalized_value=normalized,
                    confidence=confidence,
                    start_position=start_pos,
                    end_position=end_pos,
                    context=context,
                ))

            # Post-process: reclassify PERSON/ORG → ANIMAL/PLANT
            entities = self._reclassify_entities(entities, types_set)

            logger.info(
                "spacy_extraction_complete",
                entity_count=len(entities),
                types_extracted=[t.value for t in types_set],
            )

            return entities

        except Exception as e:
            logger.error(
                "spacy_extraction_failed",
                error=str(e),
            )
            # Don't re-raise - this is a fallback extractor
            return []

    def _reclassify_entities(
        self,
        entities: List[ExtractedEntityData],
        types_set: set,
    ) -> List[ExtractedEntityData]:
        """Reclassify PERSON/ORG entities that match known animal or plant names."""
        result = []
        for ent in entities:
            if ent.entity_type not in (EntityType.PERSON, EntityType.ORGANIZATION):
                result.append(ent)
                continue

            val_lower = ent.value.lower().strip()
            # Also check singular form (strip trailing 's')
            val_singular = val_lower.rstrip("s") if val_lower.endswith("s") and len(val_lower) > 3 else val_lower

            new_type = None
            if val_lower in self.ANIMAL_NAMES or val_singular in self.ANIMAL_NAMES:
                new_type = EntityType.ANIMAL
            elif val_lower in self.PLANT_NAMES or val_singular in self.PLANT_NAMES:
                new_type = EntityType.PLANT

            if new_type and new_type in types_set:
                result.append(ExtractedEntityData(
                    entity_type=new_type,
                    value=ent.value,
                    normalized_value=ent.value,
                    confidence=0.75,
                    start_position=ent.start_position,
                    end_position=ent.end_position,
                    context=ent.context,
                ))
                logger.debug(
                    "entity_reclassified",
                    value=ent.value,
                    from_type=ent.entity_type.value,
                    to_type=new_type.value,
                )
            else:
                result.append(ent)

        return result

    def _calculate_confidence(self, spacy_label: str) -> float:
        """
        Calculate confidence based on spaCy entity label.

        spaCy's NER is generally reliable, but some types are more accurate than others.
        """
        # High confidence types (90%+ accuracy in spaCy)
        high_confidence = {"PERSON", "ORG", "GPE", "DATE", "MONEY"}

        # Medium confidence types (80-90% accuracy)
        medium_confidence = {"LOC", "PRODUCT", "EVENT"}

        # Lower confidence types (70-80% accuracy)
        low_confidence = {"LANGUAGE", "QUANTITY"}

        if spacy_label in high_confidence:
            return 0.85
        elif spacy_label in medium_confidence:
            return 0.75
        elif spacy_label in low_confidence:
            return 0.65
        else:
            return 0.70  # Default

    def _normalize_value(self, entity_type: EntityType, value: str) -> Optional[str]:
        """Normalize entity value based on type."""
        if entity_type == EntityType.PERSON:
            # Capitalize names properly
            return " ".join(word.capitalize() for word in value.split())

        elif entity_type == EntityType.ORGANIZATION:
            # Keep original casing for organizations
            return value

        elif entity_type == EntityType.LOCATION:
            # Capitalize location names
            return " ".join(word.capitalize() for word in value.split())

        elif entity_type == EntityType.DATE:
            # spaCy returns dates as text, keep as-is
            # (Could add date parsing here in the future)
            return value

        elif entity_type == EntityType.MONEY:
            # Normalize money format
            return self._normalize_money(value)

        elif entity_type in (EntityType.PRODUCT, EntityType.EVENT, EntityType.LANGUAGE,
                              EntityType.ANIMAL, EntityType.PLANT):
            # Capitalize these types
            return " ".join(word.capitalize() for word in value.split())

        return None

    def _normalize_money(self, value: str) -> Optional[str]:
        """Normalize money to standard format."""
        # Extract currency symbol/name
        currency = "USD"  # Default
        if "€" in value or "euro" in value.lower():
            currency = "EUR"
        elif "£" in value or "pound" in value.lower():
            currency = "GBP"
        elif "¥" in value or "yen" in value.lower():
            currency = "JPY"
        elif "$" in value and "US" not in value and "USD" not in value:
            currency = "USD"

        # Extract amount
        amount_match = re.search(r'[\d,]+(?:\.\d{2})?', value)
        if amount_match:
            amount = amount_match.group().replace(',', '')
            return f"{currency} {amount}"

        return None
